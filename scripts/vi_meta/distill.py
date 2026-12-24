"""Generate context-conditioned Qwen targets for the existing D2L trainer."""
import argparse
import math
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from time import monotonic

from scripts.prepare_vi_datasets import normalized
from .inventory import (QWEN, RAW, cached, checksum, digest, load, read_rows,
                        run_dir, save, write_shard)
from .prepare import checked_run, parquet, tokenizer_for, tokens
from .review import authorize, issue, review_batch, verify_reviewed

INSTRUCTION = "Trả lời ngắn gọn bằng tiếng Việt. Chỉ đưa ra đáp án.\n"
FIELDS = ("input_ids", "response_start_end", "logprobs_vals", "logprobs_indices")


def validate_targets(row, vocab_size, eos=None):
    if not row["ctx_ids"] or not row["input_ids"]:
        raise ValueError("Empty context or QA")
    for ids, (start,end), values, indices in zip(*(row[k] for k in FIELDS), strict=True):
        if (not 0 < start < end == len(ids) or end > 6144
                or (eos is not None and (ids[-1] != eos or eos in ids[start:-1]))):
            raise ValueError("Invalid response bounds")
        for token, vals, idx in zip(ids[start:], values, indices, strict=True):
            if (len(vals) != 16 or len(idx) != 16 or len(set(idx)) != 16 or token not in idx
                    or any(type(i) is not int or not 0 <= i < vocab_size for i in idx)
                    or any(not math.isfinite(x) or x > 0 for x in vals)
                    or vals[idx.index(token)] < max(vals)-1e-5
                    # Binary16 storage rounds log probabilities near log(1/16) by up to .001.
                    or sum(map(math.exp, vals)) > 1.0011
                    or sum(map(math.exp, vals))+(vocab_size-16)*math.exp(min(vals)) < .9989):
                raise ValueError("Invalid top-16 log probabilities or token IDs")


def encode_pair(qa, backend, tokenizer):
    prompt = INSTRUCTION + qa["question"]
    student = tokens(tokenizer, prompt)
    teacher = tokens(tokenizer, qa["context"] + "\n\n" + prompt)
    answer, steps = backend(teacher)
    if not answer or answer[-1] != tokenizer.eos_token_id or len(answer) < 2:
        raise ValueError("Teacher failed to generate a complete answer")
    values, indices = [], []
    for step in steps:
        top = sorted(step, key=step.get, reverse=True)[:16]
        indices.append(top)
        values.append([step[i] for i in top])
    item = dict(ctx_ids=tokens(tokenizer,qa["context"]), input_ids=[student+answer],
                response_start_end=[[len(student),len(student)+len(answer)]],
                logprobs_vals=[values], logprobs_indices=[indices])
    validate_targets(item, len(tokenizer), tokenizer.eos_token_id)
    return item


def teacher_options(run_name):
    if run_name != "v4_smoke":
        return {}
    # The pinned smoke prompts fit in 604 tokens, leaving room for 128 generated tokens.
    return dict(enforce_eager=True, max_model_len=1024, max_num_seqs=1,
                max_num_batched_tokens=1024, gpu_memory_utilization=.84, swap_space=0)


def teacher_backend(revision, max_tokens=256, *, run_name=None):
    from vllm import LLM, SamplingParams
    model = LLM(model=QWEN, revision=revision, tokenizer_revision=revision,
                generation_config="vllm", seed=42, **teacher_options(run_name))
    params = SamplingParams(temperature=0, logprobs=16, max_tokens=max_tokens, seed=42)

    def answer(ids):
        result = model.generate([{"prompt_token_ids":ids}], params, use_tqdm=False)[0].outputs[0]
        if result.finish_reason != "stop" or not result.logprobs:
            return [], []
        return list(result.token_ids), [{k:v.logprob for k,v in step.items()} for step in result.logprobs]
    return answer


def publish(items, output, targets, vocab_size, eos=None, *, compact=False, minimum=None):
    counts, val, hashes, mapping = Counter(), 0, {}, {}
    pending = {"train": {}, "validation": {}}
    rejected = []

    def flush(split):
        batch = pending[split]
        if not batch:
            return
        rel = f"{split}/part-{len(mapping):05d}.parquet"
        mapping[rel] = [ids for _,ids in batch.values()]
        rows = [data for data,_ in batch.values()]
        schema = None
        if compact:
            import pyarrow as pa
            seq = pa.list_
            schema = pa.schema([("ctx_ids", seq(pa.int32())), ("input_ids", seq(seq(pa.int32()))),
                                ("response_start_end", seq(seq(pa.int32()))),
                                ("logprobs_vals", seq(seq(seq(pa.float16())))),
                                ("logprobs_indices", seq(seq(seq(pa.int32()))))])
            rows = pa.Table.from_pylist(rows).cast(schema).to_pylist()
            for data in rows:
                validate_targets(data, vocab_size, eos)
        parquet(output/rel, rows, schema)
        hashes[rel] = checksum(output/rel)
        batch.clear()

    seen = set()
    for item in items:
        i, src, split = item["id"], item["source"], item["split"]
        if i in seen:
            raise ValueError("Duplicate teacher ID")
        seen.add(i)
        if not item["accepted"]:
            rejected.append(i)
            continue
        if split == "train":
            if minimum is None and counts[src] >= targets[src]:
                continue
            counts[src] += 1
        else:
            val += 1
        data = item["data"]
        validate_targets(data, vocab_size, eos)
        key = digest(data["ctx_ids"]) if split == "train" else i
        batch = pending[split]
        if key not in batch:
            batch[key] = (dict(ctx_ids=data["ctx_ids"], **{k:[] for k in FIELDS}), [])
        row, ids = batch[key]
        for k in FIELDS:
            row[k].extend(data[k])
        ids.append(i)
        if len(batch) >= 128:
            flush(split)
    for split in pending:
        flush(split)
    gaps = {k:max(0,n-counts[k]) for k,n in targets.items()}
    enough = not any(gaps.values()) if minimum is None else sum(counts.values()) >= minimum
    save(output/"ids.json", mapping)
    save(output/"rejected.json", rejected)
    return dict(approved_train=sum(counts.values()), sources=counts, validation=val,
                shortfalls=gaps, checksums=hashes, ready=val > 0 and enough)


def input_rows(run):
    from .generate import MODEL, inputs
    from .smoke import RUN, verify
    if run.name == RUN:
        verify(run)
        return list(read_rows(run/"master.jsonl"))
    config = checked_run(run)
    _, sig = inputs(run,config["models"][config.get("generator", MODEL)])
    root = run/"questions"
    receipt = load(root/"approval.json")
    path = root/"accepted.jsonl"
    authorize(root, sig, config["targets"], None)
    if (receipt["signature"] != sig or not cached(path, sig)
            or receipt["accepted"] != checksum(path) or receipt["sample"] != checksum(root/"sample.jsonl")
            or receipt["decisions"] != checksum(root/"decisions.jsonl")):
        raise ValueError("Question approval changed")
    rows = list(read_rows(run/"master.jsonl")) + list(read_rows(path))
    pairs = {(normalized(r["context"]), normalized(r["question"])) for r in rows}
    if len(pairs) != len(rows):
        raise ValueError("Duplicate context/question")
    return sorted(rows, key=lambda r: (digest([42,r["context"]]), r["id"]))


def reviewed_targets(root, sig, sample):
    path = root/"sample_targets.jsonl"
    if not cached(path, sig):
        raise ValueError("Missing or changed teacher targets")
    expected = {r["id"]:r for r in sample}
    result = {}
    for row in read_rows(path):
        i = row["id"]
        if i not in expected or i in result or (
                ("data" in row or row["accepted"]) and
                digest(row.get("data")) != expected[i].get("teacher_hash")):
            raise ValueError("Reviewed teacher targets changed")
        result[i] = row
    if result.keys() != expected.keys():
        raise ValueError("Incomplete teacher targets")
    return result


def evaluated(rows, backend, tk, root, sig, reviewed=None):
    reviewed = reviewed or {}
    it = iter(rows)
    while batch := list(islice(it,64)):
        key = digest([sig,batch,[r["id"] for r in batch if r["id"] in reviewed]])
        path = root/"cache"/f"{key}.jsonl"
        if not cached(path, key):
            records = []
            for qa in batch:
                if qa["id"] in reviewed:
                    records.append(reviewed[qa["id"]])
                    continue
                try:
                    data = encode_pair(qa,backend,tk)
                except ValueError as exc:
                    records.append(dict(qa, accepted=False, teacher_answer="", error=str(exc)))
                    continue
                start, end = data["response_start_end"][0]
                answer = tk.decode(data["input_ids"][0][start:end-1],skip_special_tokens=True).strip()
                ok = bool(answer) and normalized(answer) == normalized(qa["reference"])
                records.append(dict(qa, data=data, teacher_hash=digest(data), teacher_answer=answer, accepted=ok))
            write_shard(path, records, key)
        yield from read_rows(path)


def distill(run, mode, backend=None, hourly=0):
    from .smoke import RUN, verify
    config = verify(run) if run.name == RUN else checked_run(run)
    rows = input_rows(run)
    root = run/"teacher"
    output = RAW/"self_gen"/QWEN/f"vi_meta_{run.name}"
    if (output/"report.json").exists():
        raise ValueError("Frozen output; use a new run")
    reviewed = {}
    sig = digest([checksum(Path(__file__)),checksum(run/"report.json"),digest(rows)])
    if mode == "sample":
        rows = review_batch(rows, "teacher", sig)
    elif mode == "expand":
        rejected = authorize(root, sig, config["targets"], hourly)
        reviewed = reviewed_targets(root, sig, read_rows(root/"sample.jsonl"))
    else:
        raise ValueError(mode)
    if not rows:
        raise ValueError("Empty teacher input")
    tk = tokenizer_for(config)
    start = monotonic()
    v4 = "generator" in config
    results = evaluated(rows, backend or teacher_backend(config["models"][QWEN], 128 if v4 else 256,
                                                       run_name=run.name),
                        tk, root, sig, reviewed)
    if mode == "sample":
        samples_with_data = list(results)
        write_shard(root/"sample_targets.jsonl", samples_with_data, sig)
        samples = [{k:v for k,v in r.items() if k != "data"} for r in samples_with_data]
        issue(root, samples, "teacher", sig, monotonic()-start)
        return dict(samples=len(samples), matches=sum(r["accepted"] for r in samples))
    items = (dict(r,accepted=r["accepted"] and r["id"] not in rejected)
             for r in verify_reviewed(root,results))
    minimum = config["levels"][run.name.removeprefix("v4_")]["min_qa"] if v4 else None
    report = publish(items,output,config["targets"],len(tk),tk.eos_token_id,compact=v4,minimum=minimum)
    report.update(signature=sig, decisions=checksum(root/"decisions.jsonl"),
                  reference_validation=sum(r["split"] == "validation" for r in rows))
    save(output/"report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--mode", choices=["sample","expand"], required=True)
    parser.add_argument("--hourly", type=float, default=0)
    args = parser.parse_args()
    print(distill(run_dir(args.run),args.mode,hourly=args.hourly))
