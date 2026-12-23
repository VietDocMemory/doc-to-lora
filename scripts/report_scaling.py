"""Verify aligned diagnostic runs and build a Markdown comparison after E4."""

import json
from hashlib import sha256

from scripts.eval_scaling import DATA, MODES, ORIGINAL, OUT, aggregate, ev, repetition


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def check_pairs(samples, predictions):
    for row, pred in zip(samples, predictions, strict=True):
        if any(row[k] != pred[k] for k in ("sample_id", "split", "chunks", "question", "answer")):
            raise ValueError(f"Misaligned prediction: {row['sample_id']}")


def main():
    samples = read_rows(DATA)
    if len(set(r["sample_id"] for r in samples)) != 60 or len(samples) != 60:
        raise ValueError("Expected 60 unique diagnostic rows")
    rescore = json.loads((OUT / "E0_rescored.json").read_text())
    if sha256(ORIGINAL.read_bytes()).hexdigest() != rescore["original_sha256"]:
        raise ValueError("Original Tiny file changed")
    old = [r["methods"]["Doc-to-LoRA"]["prediction"] for r in read_rows(ORIGINAL)]
    results = {}
    lines = ["# Ablation scaling – SakanaAI Qwen3-4B", "",
             "ρ: trung bình theo lớp tại token cuối của prompt. Rep: tỷ lệ câu có "
             "ít nhất một 4-gram chuẩn hóa xuất hiện ≥3 lần. VRAM: đỉnh cấp phát PyTorch.",
             "E4 dùng backbone BF16 và encoder NF4; latency gồm chi phí chuyển CPU/GPU.",
             "Chỉ dùng validation để so sánh cấu hình. Nhóm dài đều có đáp án.", ""]
    for exp, mode in MODES.items():
        folder = OUT / exp
        cfg = json.loads((folder / "config.json").read_text())
        if cfg["data_sha256"] != sha256(DATA.read_bytes()).hexdigest() or cfg["lora_scaling_mode"] != mode:
            raise ValueError(f"Incorrect configuration: {exp}")
        rows = read_rows(folder / "predictions.jsonl")
        check_pairs(samples, rows)
        for r in rows:
            scores = ev.metrics(r["prediction"], r, r["latency_ms"])
            if (any(scores[k] != r[k] for k in scores) or r["projections"] != 36
                    or repetition(r["prediction"]) != (r["repeated"], r["repeat_fraction"])):
                raise ValueError(f"Check metrics for {exp}: {r['sample_id']}")
        if exp == "E0":
            changes = [r["sample_id"] for r in rows if r["split"] == "test"
                       and old[int(r["sample_id"].split(":")[-1])] != r["prediction"]]
            lines.append(f"E0: {len(changes)}/32 dự đoán Tiny khác bản gốc. {changes or ''}")
        results[exp] = rows

    groups = {"1–4 chunks": lambda r: r["chunks"] <= 4,
              "6–8 chunks": lambda r: r["chunks"] >= 6,
              "Validation": lambda r: r["split"] == "validation",
              "Tiny dài": lambda r: r["split"] == "test" and r["chunks"] >= 6}
    for name, select in groups.items():
        lines.extend(["", "## " + name, "",
                      "| Run | n | EM % | F1 % | ROUGE-L % | Acc % | Rep % | ρ | ms | MiB |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for exp, rows in results.items():
            s = aggregate([r for r in rows if select(r)])
            pct = " | ".join(f"{s[k]*100:.2f}" for k in
                             ["em", "f1", "rouge_l", "answerability_accuracy", "repetition_rate"])
            lines.append(f"| {exp} | {s['n']} | {pct} | {s['rho']:.4f} | "
                         f"{s['latency_ms']:.0f} | {s['peak_vram_mib']:.0f} |")
    report = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
