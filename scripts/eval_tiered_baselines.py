"""Compare four QA methods on VietDoc Tiny and Enterprise using the same Qwen base.

From the repo root in the project's CUDA/FlashAttention environment:
    PYTHONPATH=src python -m scripts.eval_tiered_baselines
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

if __package__:
    from .eval_pilot_viquad import REFUSAL, abstains as vi_abstains, score, tokens
    from .vi_pipeline import ROOT, load_env, required_env
else:
    from eval_pilot_viquad import REFUSAL, abstains as vi_abstains, score, tokens
    from vi_pipeline import ROOT, load_env, required_env


BASE = "Qwen/Qwen3-4B-Instruct-2507"
CHECKPOINT_REPO = "namviet157/qwen-4b-d2l-vietnamese"
CHECKPOINT_FILE = "pilot/checkpoint-3000/pytorch_model.bin"
EMBEDDER = "BAAI/bge-m3"
RERANKER = "BAAI/bge-reranker-v2-m3"
MAX_NEW_TOKENS = 96
METHODS = ("Full Context", "RAG", "Doc-to-LoRA", "TrustMargin")
INPUTS = {
    "vietdoc_tiny": ("vietdoc_tiny", 447),
    "enterprise_stress": ("vietdoc_enterprise_stress", 931),
    "endoc_tiny": ("endoc_tiny", 400),
    "vietdoc_small": ("vietdoc_small", 500),
    "endoc_small": ("endoc_small", 500),
}
DEFAULT_INPUTS = ("vietdoc_tiny", "enterprise_stress")
FIELDS = ("em", "f1", "rouge_l", "answerability_accuracy", "false_refusal_rate", "latency_ms")
REFUSALS = {
    "vi": REFUSAL,
    "en": "Based on the information provided in the context, there is insufficient data to answer this question.",
}
SYSTEM = {
    "vi": ("Trả lời ngắn gọn bằng tiếng Việt và chỉ dựa trên thông tin có căn cứ. "
           f"Nếu không đủ bằng chứng, trả lời nguyên văn: {REFUSALS['vi']}"),
    "en": ("Answer briefly in English using only supported information. "
           f"If the evidence is insufficient, respond exactly: {REFUSALS['en']}"),
}


def check_input_digest(path, expected=None):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"{path}: SHA-256 mismatch; use the benchmark release's original test input")
    return actual


def read_inputs(root, names=DEFAULT_INPUTS, expected_digests=None):
    inputs = {}
    for name in names:
        folder, expected = INPUTS[name]
        lang = "en" if name.startswith("endoc_") else "vi"
        path = root / folder / "test.jsonl"
        digest = check_input_digest(path, expected_digests[name] if expected_digests is not None else None)
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        ids = {row["sample_id"] for row in rows}
        if len(rows) != expected or len(ids) != expected:
            raise ValueError(f"{path}: expected {expected} unique samples")
        for row in rows:
            chunks = row["chunks"]
            if (row["split"] != "test" or row["lang"] != lang or not 1 <= len(chunks) <= 8
                    or row["context"] != "\n\n".join(chunks) or not row["question"].strip()
                    or not row["answer"].strip() or type(row["is_impossible"]) is not bool
                    or row["is_impossible"] != (row["answer"] == REFUSALS[lang])
                    or (name == "enterprise_stress" and type(row.get("has_prior_trap")) is not bool)):
                raise ValueError(f"{path}: invalid sample {row['sample_id']}")
        labels = Counter("Unanswerable" if row["is_impossible"] else "Answerable" for row in rows)
        print(f"{name}: {len(rows)} QA; {dict(labels)}; prior traps: "
              f"{sum(row.get('has_prior_trap', False) for row in rows)}", flush=True)
        inputs[name] = (rows, digest)
    return inputs


def abstains(prediction, lang):
    if lang == "vi":
        return vi_abstains(prediction)
    return tokens(prediction) in [tokens(phrase) for phrase in (
        "", REFUSALS["en"], "I don't know", "I cannot answer", "Insufficient information",
        "There is not enough information to answer this question.",
        "The context does not provide enough information to answer.",
    )]


def choose_trusted(scored_answers, threshold, lang="vi"):
    eligible = [(answer, margin) for answer, margin in scored_answers
                if not abstains(answer, lang) and margin > threshold]
    return max(eligible, key=lambda pair: pair[1])[0] if eligible else REFUSALS[lang]


def metrics(prediction, row, latency_ms):
    impossible = row["is_impossible"]
    refused = abstains(prediction, row.get("lang", "vi"))
    em, f1, rouge_l = ((float(refused),) * 3 if impossible else
                      score("" if refused else prediction, [row["answer"]]))
    return dict(prediction=prediction, refused=refused, is_impossible=impossible,
                answerability_accuracy=refused == impossible, latency_ms=latency_ms,
                em=em, f1=f1, rouge_l=rouge_l)


def summarize(rows):
    if not rows:
        return {"n": 0, **dict.fromkeys(FIELDS)}
    answerable = [row for row in rows if not row["is_impossible"]]
    result = {key: mean(row[key] for row in rows) for key in FIELDS
              if key not in {"false_refusal_rate", "latency_ms"}}
    measured = [row["latency_ms"] for row in rows if row["latency_ms"] is not None]
    result["latency_ms"] = mean(measured) if measured else None
    result["false_refusal_rate"] = mean(row["refused"] for row in answerable) if answerable else None
    return {"n": len(rows), **result}


def dummy_row(row, index):
    lang = row.get("lang", "vi")
    wrong = "Dummy incorrect answer" if lang == "en" else "Đáp án giả lập sai"
    choices = (row["answer"], REFUSALS[lang], wrong)
    return dict(sample_id=row["sample_id"], source=row["source"], question=row["question"],
                answer=row["answer"], is_impossible=row["is_impossible"], dry_run=True,
                has_prior_trap=row.get("has_prior_trap", False),
                methods={name: metrics(choices[(index + offset) % len(choices)], row, None)
                         for offset, name in enumerate(METHODS)})


class Evaluator:
    def __init__(self, checkpoint, revisions, token, threshold):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        from ctx_to_lora.data.processing import tokenize_ctx_text
        from ctx_to_lora.model_loading import get_tokenizer
        from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

        self.torch = torch
        self.threshold = threshold
        self.tokenize_ctx = tokenize_ctx_text
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        if state["base_model_name_or_path"] != BASE:
            raise ValueError(f"Pilot checkpoint uses {state['base_model_name_or_path']}, expected {BASE}")
        self.d2l = ModulatedPretrainedModel.from_state_dict(
            state, train=False, use_sequence_packing=False, use_flash_attn=True,
            base_model_kwargs={"revision": revisions[BASE]},
        ).eval()
        self.d2l.reset()
        self.base = self.d2l.base_model
        self.device = self.d2l.device
        self.tokenizer = get_tokenizer(BASE, tokenizer_kwargs={"revision": revisions[BASE], "token": token})
        ctx_name = self.d2l.ctx_encoder.base_model.name_or_path
        self.ctx_tokenizer = self.tokenizer if ctx_name == BASE else get_tokenizer(ctx_name)

        self.embed_tokens = AutoTokenizer.from_pretrained(EMBEDDER, revision=revisions[EMBEDDER], token=token)
        self.rank_tokens = AutoTokenizer.from_pretrained(RERANKER, revision=revisions[RERANKER], token=token)
        self.embedder = AutoModel.from_pretrained(
            EMBEDDER, revision=revisions[EMBEDDER], token=token, torch_dtype=torch.bfloat16,
        ).to(self.device).eval()
        self.reranker = AutoModelForSequenceClassification.from_pretrained(
            RERANKER, revision=revisions[RERANKER], token=token, torch_dtype=torch.bfloat16,
        ).to(self.device).eval()

    def prompt(self, question, context=None, lang="vi"):
        q_label, c_label = ("Question", "Context") if lang == "en" else ("Câu hỏi", "Ngữ cảnh")
        request = f"{q_label}: {question}"
        if context is not None:
            request = f"{c_label}:\n{context}\n\n{request}"
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM[lang]}, {"role": "user", "content": request}],
            add_generation_prompt=True, return_tensors="pt", return_dict=False,
        ).to(self.device)

    def generate(self, model, ids, **context_args):
        tokens = model.generate(
            input_ids=ids, attention_mask=self.torch.ones_like(ids), do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS, pad_token_id=self.tokenizer.pad_token_id,
            temperature=None, top_p=None, top_k=None, **context_args,
        )
        return self.tokenizer.decode(tokens[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def retrieve(self, question, chunks):
        encoded = self.embed_tokens([question, *chunks], padding=True, truncation=True,
                                    max_length=1024, return_tensors="pt").to(self.device)
        cls = self.embedder(**encoded).last_hidden_state[:, 0].float()
        vectors = self.torch.nn.functional.normalize(cls, dim=-1)
        dense = (vectors[1:] @ vectors[0]).tolist()
        ranked = sorted(range(len(chunks)), key=lambda i: (-dense[i], i))[:6]
        pairs = self.rank_tokens([(question, chunks[i]) for i in ranked], padding=True,
                                 truncation=True, max_length=1024, return_tensors="pt").to(self.device)
        relevance = self.reranker(**pairs).logits.flatten().tolist()
        reranked = sorted(zip(ranked, relevance), key=lambda pair: (-pair[1], pair[0]))[:3]
        indices = [i for i, _ in reranked]
        return indices, "\n\n".join(chunks[i] for i in indices)

    def compressed(self, question_ids, chunks):
        ids = self.tokenize_ctx({"context": chunks}, self.ctx_tokenizer)["ctx_ids"]
        if max(map(len, ids)) > 512:
            raise ValueError("A chunk is over 512 tokens with the pilot context template")
        tensors = [self.torch.tensor(x, device=self.device) for x in ids]
        pad = self.torch.nn.utils.rnn.pad_sequence
        self.d2l.patch_lora_forward()
        try:
            return self.generate(
                self.d2l, question_ids, ctx_ids=pad(tensors, batch_first=True, padding_value=0),
                ctx_attn_mask=pad([self.torch.ones_like(x) for x in tensors], batch_first=True),
                n_ctx_chunks=self.torch.tensor([len(tensors)], device=self.device, dtype=self.torch.int32),
            )
        finally:
            self.d2l.reset()

    def log_probability(self, prompt_ids, completion):
        token_count = completion.shape[1]
        ids = self.torch.cat((prompt_ids, completion), dim=1)
        logits = self.base(input_ids=ids, use_cache=False, logits_to_keep=token_count + 1).logits
        logp = logits[:, :-1].float().log_softmax(dim=-1)
        return logp.gather(-1, completion.unsqueeze(-1)).mean().item()

    def trust(self, candidates, rag_ids, question_ids, lang="vi"):
        scores = {}
        for prediction in dict.fromkeys(candidates):
            if abstains(prediction, lang):
                continue
            continuation = self.tokenizer(prediction, add_special_tokens=False,
                                          return_tensors="pt").input_ids.to(self.device)
            if continuation.shape[1]:
                scores[prediction] = (self.log_probability(rag_ids, continuation)
                                      - self.log_probability(question_ids, continuation))
        return choose_trusted(scores.items(), self.threshold, lang), scores

    def timed(self, run, *args):
        self.torch.cuda.synchronize(self.device)
        start = perf_counter()
        result = run(*args)
        self.torch.cuda.synchronize(self.device)
        return result, (perf_counter() - start) * 1000

    def run_row(self, row):
        question, chunks = row["question"], row["chunks"]
        lang = row.get("lang", "vi")
        with self.torch.inference_mode():
            full, full_ms = self.timed(
                lambda: self.generate(self.base, self.prompt(question, row["context"], lang=lang)))

            def run_rag():
                indices, context = self.retrieve(question, chunks)
                ids = self.prompt(question, context, lang=lang)
                return self.generate(self.base, ids), ids, indices

            (rag, rag_ids, indices), rag_ms = self.timed(run_rag)

            def run_d2l():
                ids = self.prompt(question, lang=lang)
                return self.compressed(ids, chunks), ids

            (d2l, question_ids), d2l_ms = self.timed(run_d2l)
            (trust, margins), judge_ms = self.timed(self.trust, (rag, d2l), rag_ids, question_ids, lang)
        predictions = (full, rag, d2l, trust)
        elapsed = (full_ms, rag_ms, d2l_ms, rag_ms + d2l_ms + judge_ms)
        return dict(sample_id=row["sample_id"], source=row["source"], question=question,
                    answer=row["answer"], is_impossible=row["is_impossible"],
                    has_prior_trap=row.get("has_prior_trap", False),
                    rag_chunk_indices=indices, trust_margins=margins, trust_judge_ms=judge_ms,
                    methods={method: metrics(text, row, ms)
                             for method, text, ms in zip(METHODS, predictions, elapsed, strict=True)})


def write_report(output, name, predictions, config):
    groups = {
        "Overall": predictions,
        "Answerable": [r for r in predictions if not r["is_impossible"]],
        "Unanswerable": [r for r in predictions if r["is_impossible"]],
    }
    if name == "enterprise_stress":
        groups["has_prior_trap"] = [r for r in predictions if r["has_prior_trap"]]
    report = {group: {method: summarize([r["methods"][method] for r in rows])
                      for method in METHODS} for group, rows in groups.items()}
    (output / "summary.json").write_text(
        json.dumps({"config": config, "groups": report}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [f"# {name}", "",
             "False Refusal Rate is measured among gold answerables. Empty groups are N/A.",
             ("**CPU dry-run: dummy predictions only; no inference or latency measurements.**"
              if config.get("dry_run") else
              "TrustMargin latency is serial-equivalent: RAG + Doc-to-LoRA + evidence scoring. "
              "GPU synchronization is included; loading and warm-up are excluded."), "",
             "| Group | Method | N | EM | F1 | ROUGE-L | Answerability Accuracy | False Refusal Rate | Mean latency (ms) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, methods in report.items():
        for method, stats in methods.items():
            values = ["—" if stats[key] is None else
                      f"{stats[key]:.1f}" if key == "latency_ms" else f"{stats[key]:.2%}"
                      for key in FIELDS]
            lines.append(f"| {group} | {method} | {stats['n']} | {' | '.join(values)} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_datasets(inputs, output_root, limit, predict, config, overwrite=False):
    for name, (rows, sha256) in inputs.items():
        output = output_root / name
        output.mkdir(parents=True, exist_ok=True)
        rows = rows[:limit]
        predictions = []
        path = output / "predictions.jsonl"
        with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
            for i, row in enumerate(rows):
                result = predict(row, i)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                predictions.append(result)
                if (i + 1) % 100 == 0 or i + 1 == len(rows):
                    print(f"{name}: {i + 1}/{len(rows)}", flush=True)
        write_report(output, name, predictions, {**config, "input_sha256": sha256})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/tiered_benchmarks/master_jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "eval_results/tiered_eval")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/tiered_benchmarks/eval_inputs.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--dry-run", action="store_true", help="CPU-only dummy scoring and reports")
    parser.add_argument("--datasets", nargs="+", choices=INPUTS, default=DEFAULT_INPUTS)
    parser.add_argument("--limit", type=int, help="Smoke run per dataset; writes under output/smoke")
    parser.add_argument("--trust-threshold", type=float, default=0.0,
                        help="Fixed evidence log-likelihood gain per token; no test-set fitting")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    expected_digests = json.loads(args.manifest.read_text(encoding="utf-8"))
    inputs = read_inputs(args.input, args.datasets, expected_digests)
    if args.check_inputs:
        return
    if args.dry_run:
        run_datasets(inputs, args.output / "dry_run", args.limit, dummy_row,
                     {"dry_run": True, "inference": False}, overwrite=True)
        return

    import torch
    if not torch.cuda.is_available():
        parser.exit(2, "CUDA is unavailable. The pilot requires a CUDA/bfloat16/FlashAttention runner; no inference was run.\n")
    if not torch.cuda.is_bf16_supported():
        parser.exit(2, "This CUDA GPU does not support the pilot's bfloat16 dtype.\n")
    try:
        import flash_attn  # noqa: F401
    except ImportError as exc:
        parser.exit(2, f"Install the project's CUDA-matched FlashAttention 2 before eval: {exc}\n")

    from huggingface_hub import HfApi, hf_hub_download

    load_env()
    token = required_env("HF_TOKEN")
    api = HfApi(token=token)
    revisions = {repo: api.model_info(repo).sha for repo in (BASE, CHECKPOINT_REPO, EMBEDDER, RERANKER)}
    checkpoint = hf_hub_download(CHECKPOINT_REPO, CHECKPOINT_FILE, revision=revisions[CHECKPOINT_REPO], token=token)
    evaluator = Evaluator(checkpoint, revisions, token, args.trust_threshold)
    output_root = args.output if args.limit is None else args.output / "smoke"
    config = dict(model_revisions=revisions, checkpoint=CHECKPOINT_FILE, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, max_new_tokens=MAX_NEW_TOKENS, decoding="greedy",
                  trust_threshold=args.trust_threshold,
                  trust_score="mean log p(answer | retrieved context, question) - mean log p(answer | question)",
                  smoke=args.limit is not None)
    evaluator.run_row(next(iter(inputs.values()))[0][0])
    run_datasets(inputs, output_root, args.limit, lambda row, _: evaluator.run_row(row), config)


if __name__ == "__main__":
    main()
