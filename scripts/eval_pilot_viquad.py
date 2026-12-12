"""Evaluate the Vietnamese pilot checkpoint from the repository root.

Requires the project's inference dependencies, tokenizers 0.21.0, and a
FlashAttention 2 build matching the installed CUDA-enabled PyTorch.
PYTHONPATH=src .venv/bin/python -m scripts.eval_pilot_viquad
"""

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

if __package__:
    from .prepare_vi_datasets import REFUSAL
else:
    from prepare_vi_datasets import REFUSAL

PILOT = "pilot/checkpoint-1000"
VIETDOC = "namviet157/VietDoc"
VIETDOC_REV = "a2882391f186bdeb91c39e1f373e257da9454607"
UIT = "taidng/UIT-ViQuAD2.0"
UIT_REV = "406f09a45cc106a8f7b7fd0c25078883fe58cb1f"


def tokens(text):
    text = unicodedata.normalize("NFC", text.casefold())
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split()


NO_ANSWER = {
    tuple(tokens(text)) for text in (
        "", REFUSAL, "Không có đủ thông tin để trả lời câu hỏi này.",
        "Không đủ thông tin để trả lời câu hỏi này.", "Không có thông tin.",
        "Không đủ thông tin.", "Không thể trả lời.", "Không có đáp án.",
    )
}


def abstains(prediction):
    return tuple(tokens(prediction)) in NO_ANSWER


def join_validation(vietdoc, metadata):
    remaining = {}
    ids = set()
    for row in metadata:
        key = row["context"].strip(), row["question"].strip()
        row_id = row["id"]
        if key in remaining or row_id in ids:
            raise ValueError(f"Duplicate UIT validation question: {row_id}")
        remaining[key] = row
        ids.add(row_id)
    joined = []
    for row in vietdoc:
        question, = row["prompts"]
        key = row["context"].strip(), question.strip()
        gold = remaining.pop(key)
        references = (gold["answers"] or {}).get("text") or []
        if gold["is_impossible"] == bool(references):
            raise ValueError(f"Inconsistent gold references for {gold['id']}")
        joined.append(dict(id=gold["id"], question=key[1], context=key[0],
                           is_impossible=gold["is_impossible"], references=references))
    if remaining:
        raise ValueError(f"VietDoc omitted {len(remaining)} validation questions")
    return joined


def lcs_length(left, right):
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, target in enumerate(right):
            current.append(previous[index] + 1 if token == target
                           else max(current[-1], previous[index + 1]))
        previous = current
    return previous[-1]


def score(prediction, references):
    if not references:
        return (1.0, 1.0, 1.0) if abstains(prediction) else (0.0, 0.0, 0.0)
    pred = [] if abstains(prediction) else tokens(prediction)
    scores = []
    for reference in references:
        gold = tokens(reference)
        total = len(pred) + len(gold)
        overlap = sum((Counter(pred) & Counter(gold)).values())
        scores.append((float(pred == gold), 2 * overlap / total if total else 1.0,
                       2 * lcs_length(pred, gold) / total if total else 1.0))
    return tuple(map(max, zip(*scores)))


def summarize(rows):
    if not rows:
        return {"count": 0}
    fields = ("em", "f1", "rouge_l", "answerability_correct", "abstained", "latency_ms")
    result = {"count": len(rows), **{field: mean(row[field] for row in rows) for field in fields}}
    result["peak_allocated_mib"] = max(row["peak_allocated_mib"] for row in rows)
    return result


def write_report(output, summary, rows):
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = [
        "# Doc-to-LoRA: UIT-ViQuAD 2.0 validation",
        "",
        f"- Checkpoint: `{summary['checkpoint']}`",
        f"- Base model: `{summary['base_model']}` (the model stored in the checkpoint)",
        f"- Dataset: `{VIETDOC}` / `ViQuAD2.0` (`viquad_only` path). "
        f"Gold answers and `is_impossible`: exact context/question join to `{UIT}` validation.",
        f"- GPU: {summary['gpu']}; CUDA {summary['cuda']}; BF16 model, NF4 context encoder "
        f"with BF16 compute, FP32 hypernetwork; greedy, max {summary['max_new_tokens']} new tokens.",
        f"- Attention: FlashAttention {summary['flash_attention_version']}. "
        f"Generations reaching the token cap: {summary['generation_limit_hits']}.",
        "- EM/F1/ROUGE-L: NFC, casefold, punctuation as word boundaries, whitespace tokens. "
        "Each takes its own best score across gold answers. For impossible questions, an "
        "empty output or a recognized refusal gets 1 on all three metrics.",
        "- Answerability accuracy: emitted an answer on answerable questions, abstained on "
        "impossible questions. EM is the exact answer accuracy.",
        "- Latency includes context internalization, question encoding, generation and decoding; "
        "CUDA is synchronized and model loading/warm-up are excluded.",
        f"- PyTorch peak reserved during measurement: {summary['peak_reserved_mib']:.1f} MiB.",
        "",
        "| Group | N | EM | F1 | ROUGE-L | Answerability | Abstained | Mean latency (ms) | Peak allocated (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, stats in summary["groups"].items():
        if stats["count"]:
            report.append(
                f"| {group} | {stats['count']} | {stats['em']:.2%} | {stats['f1']:.2%} | "
                f"{stats['rouge_l']:.2%} | {stats['answerability_correct']:.2%} | {stats['abstained']:.2%} | "
                f"{stats['latency_ms']:.1f} | {stats['peak_allocated_mib']:.1f} |"
            )
    for impossible, label in ((False, "Answerable"), (True, "Unanswerable")):
        report.extend(("", f"## Examples: {label}", ""))
        examples = [row for row in rows if row["is_impossible"] == impossible][:5]
        for row in examples:
            report.append(f"- **{row['id']}** — {row['question']}")
            report.append(f"  - Prediction: {row['prediction'] or '(empty)'}")
            report.append(f"  - References: {' / '.join(row['references']) or '(no answer)'}")
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts") / PILOT / "pytorch_model.bin",
                        help="Local PyTorch checkpoint; only load a trusted checkpoint.")
    parser.add_argument("--output", type=Path, default=Path("eval_results/pilot_ckpt1000"))
    parser.add_argument("--smoke", action="store_true", help="Evaluate five rows per gold class.")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    import flash_attn
    import pyarrow.parquet as pq
    import torch
    from dotenv import load_dotenv
    from huggingface_hub import hf_hub_download

    from ctx_to_lora.model_loading import get_tokenizer
    from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

    load_dotenv()
    view = hf_hub_download(VIETDOC, "vi_data/viquad_only/validation/data.parquet",
                           repo_type="dataset", revision=VIETDOC_REV)
    gold = hf_hub_download(UIT, "data/validation-00000-of-00001.parquet",
                           repo_type="dataset", revision=UIT_REV)
    examples = join_validation(pq.read_table(view).to_pylist(), pq.read_table(gold).to_pylist())
    if args.smoke:
        examples = ([row for row in examples if not row["is_impossible"]][:5]
                    + [row for row in examples if row["is_impossible"]][:5])
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = []
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    base = checkpoint["base_model_name_or_path"]
    model = ModulatedPretrainedModel.from_state_dict(
        checkpoint, train=False, use_sequence_packing=False, use_flash_attn=True,
    ).eval()
    del checkpoint
    tokenizer = get_tokenizer(base)

    @torch.inference_mode()
    def predict(row):
        with torch.cuda.device(model.device):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            try:
                model.internalize(row["context"])
                messages = [{"role": "system", "content": ""}, {"role": "user", "content": row["question"]}]
                ids = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, return_tensors="pt",
                ).to(model.device)
                generated = model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                    max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                    temperature=None, top_p=None, top_k=None,
                )
                continuation = generated[0, ids.shape[1]:].tolist()
                prediction = tokenizer.decode(continuation, skip_special_tokens=True).strip()
                torch.cuda.synchronize()
                latency = (perf_counter() - start) * 1000
                peak = torch.cuda.max_memory_allocated() / 2**20
            finally:
                model.reset()
        return prediction, latency, peak, len(continuation)

    predict(examples[0])
    torch.cuda.empty_cache()
    with (args.output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for index, row in enumerate(examples, start=1):
            prediction, latency, peak, generated_tokens = predict(row)
            abstained = abstains(prediction)
            em, f1, rouge_l = score(prediction, row["references"])
            result = {key: value for key, value in row.items() if key != "context"}
            result.update(prediction=prediction, abstained=abstained,
                          answerability_correct=abstained == row["is_impossible"],
                          em=em, f1=f1, rouge_l=rouge_l, latency_ms=latency,
                          peak_allocated_mib=peak, generated_tokens=generated_tokens)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            predictions.append(result)
            if index % 100 == 0 or index == len(examples):
                print(f"Scored {index}/{len(examples)}", flush=True)

    summary = dict(
        checkpoint=PILOT, checkpoint_path=str(args.checkpoint),
        dataset=VIETDOC, dataset_revision=VIETDOC_REV, metadata=UIT, metadata_revision=UIT_REV,
        base_model=base, base_model_revision=model.config._commit_hash,
        gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch_version=torch.__version__,
        flash_attention_version=flash_attn.__version__, smoke=args.smoke,
        max_new_tokens=args.max_new_tokens,
        generation_limit_hits=sum(row["generated_tokens"] == args.max_new_tokens for row in predictions),
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        groups={
            "Overall": summarize(predictions),
            "Answerable": summarize([row for row in predictions if not row["is_impossible"]]),
            "Unanswerable": summarize([row for row in predictions if row["is_impossible"]]),
        },
    )
    write_report(args.output, summary, predictions)


if __name__ == "__main__":
    main()
