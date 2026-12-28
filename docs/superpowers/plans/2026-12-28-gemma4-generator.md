# Gemma 4 Question Generator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dùng Gemma 4 12B bản gốc để sinh câu hỏi cho ViD2L pilot/full và chuẩn bị phép thử độc lập trên 100 bài mới.

**Architecture:** `v4.config(level)` hợp nhất cấu hình generator riêng vào cấu hình nền. `generate` chọn backend theo model trong manifest, giữ chung quy trình lấy mẫu, ký và duyệt. Thử nghiệm Wikipedia dùng chung backend và prompt, ghi kết quả riêng.

**Tech Stack:** Python, Transformers 5.27.1 trong môi trường GPU riêng, PyTorch BF16, pytest.

**Spec:** [Thiết kế đã duyệt và đề xuất tích hợp](../specs/2026-12-28-gemma4-generator-design.md)

## Global Constraints

- `google/gemma-4-12B-it` revision `43c9d014b231474fa7212dbb48a762566c2b255d`, BF16, dự kiến A100 80 GB. Không thuê GPU, tải trọng số hay chạy job trong quá trình triển khai CPU.
- Giữ `v4_smoke`, Qwen teacher/student, kiểm toán nguồn, ngưỡng 95% từng nhóm, không rò rỉ, Exact Match và preflight. Không sửa file đã khóa nêu ở mục 4 của tài liệu bàn giao.
- Không ghi đè dữ liệu, tự điền phiếu hoặc đưa thử nghiệm Wikipedia vào train. Chạy kiểm thử từ gốc repo có `PYTHONPATH=src`; dùng môi trường CPU tách biệt nếu thiếu phụ thuộc.

## Review Focus

1. Smoke hoặc manifest đối chứng vô tình chuyển sang Gemma.
2. Thay đổi prompt, revision hay backend nhưng vẫn dùng cache và chữ ký cũ.
3. Câu hỏi lặp, sai bằng chứng hoặc JSON bị cắt được giữ lại.
4. Thiếu GPU BF16, sai model hoặc nhầm thư viện của teacher.
5. Lấy lại bài cũ, thiếu 50 bài hợp lệ hoặc dùng phiếu thử để mở rộng.

---

### Task 1: Phân tách cấu hình

**Files:** tạo `configs/vi_meta_gemma4.json`; sửa `scripts/vi_meta/v4.py`, `tests/test_vi_meta_v4.py`.

**Interfaces:** `config(level: str) -> dict` cho `pilot`, `full`; `smoke.settings()` đọc file nền như trước.

- [ ] Sửa `test_v4_levels_use_sakana_and_total_qa_after_filtering` và thêm `test_generator_does_not_change_smoke`:

```python
assert cfg["generator"] == "google/gemma-4-12B-it"
assert cfg["models"][cfg["generator"]] == "43c9d014b231474fa7212dbb48a762566c2b255d"
assert smoke.settings()["generator"] == "Qwen/Qwen3-14B"
assert cfg["models"]["Qwen/Qwen3-4B-Instruct-2507"] == smoke.settings()["models"]["Qwen/Qwen3-4B-Instruct-2507"]
```

- [ ] Chạy `python -m pytest tests/test_vi_meta_v4.py -k "v4_levels or generator" -q`; xác nhận sai generator.
- [ ] Nạp cấu hình riêng cho pilot/full, chỉ hợp nhất generator, revision và thiết lập sinh. Giữ tên run để `preflight` và `distill` nhận đúng cấp. Giữ chặn `Frozen run` và lưu cấu hình đầy đủ trong manifest.
- [ ] Chạy lại kiểm thử trên; yêu cầu tất cả đạt và quota vẫn là 10.000/100.000.
- [ ] Commit cục bộ: `feat: pin Gemma 4 for new ViD2L pilot and full runs`.

### Task 2: Sinh hai lượt và kiểm tra chữ ký

**Files:** tạo `scripts/vi_meta/gemma4.py`, `requirements-gemma4.txt`, `tests/test_vi_meta_gemma4.py`; sửa `scripts/vi_meta/generate.py`.

**Interfaces:** `gemma4.prompt(context: str, previous: list[dict], turn: int) -> str`, `gemma4.backend(revision: str)` trả callable nhận prompt và trả danh sách QA. Giữ `generate.inputs(root, revision)` cho `distill.input_rows`.

- [ ] Thêm `test_two_turns`, `test_bad_output`, `test_signature`, `test_backend` với backend giả và thư mục tạm:

```python
assert len(calls) == 2 and first_question in calls[1] and first_question not in calls[0]
assert [r["question"] for r in rows] == [first_question, second_question]
assert changed_signature != original_signature
assert model_revision == processor_revision == revision
```

- [ ] Kiểm tra `ValueError` khi JSON bị cắt hoặc quá 5 mục; loại bằng chứng giả và trùng lặp. Kiểm tra lỗi rõ ràng trước tải model khi thiếu CUDA/BF16 hoặc sai revision.
- [ ] Chạy `python -m pytest tests/test_vi_meta_gemma4.py -q`; xác nhận thiếu backend.
- [ ] Dùng prompt trong spec cho `single`, truyền lượt rõ ràng ngay cả khi lượt đầu rỗng. Khóa seed 42, greedy, thinking tắt, 1.024 token đầu ra. Tải lười model và processor theo model card, chỉ đọc phản hồi mới hoàn chỉnh. Ghi phụ thuộc riêng, không đổi `pyproject.toml` hoặc `uv.lock`.
- [ ] Đưa revision, cấu hình sinh, checksum module backend và prompt vào chữ ký tính lại được trên CPU. Kiểm tra manifest Gemma trước tạo backend. Giữ đường chạy Qwen, ghi rõ việc thay `generate.py` sẽ làm chữ ký sinh câu hỏi cũ mất hiệu lực.
- [ ] Chạy `python -m pytest tests/test_vi_meta_gemma4.py tests/test_vi_meta_v4.py -q`; yêu cầu đạt, không tải model.
- [ ] Commit cục bộ: `feat: generate grounded Vietnamese questions with Gemma 4`.

### Task 3: Thử nghiệm Wikipedia và hướng dẫn máy thuê

**Files:** tạo `scripts/vi_meta/gemma4_trial.py`, `tests/test_vi_meta_gemma4_trial.py`; cập nhật `docs/vi-d2l-handoff.md`, `docs/vi-d2l-smoke.md`, `docs/vi-meta-training.md`.

**Interfaces:** `validate_articles(articles: list[dict], history: list[dict]) -> None`, `review_sample(rows: list[dict]) -> list[dict]`; dùng backend Task 2 và `wiki_strict.reject`.

- [ ] Thêm `test_fresh_articles`, `test_review_sample`, `test_trial_isolation`: từ chối thiếu lịch sử, URL/ID/nội dung lặp, số bài khác 100, thiếu nguồn duyệt, dưới 50 bài có QA hoặc thư mục đích đã tồn tại.

```python
assert len(sample) == len({row["url"] for row in sample}) == 50
assert not (out / "approval.json").exists()
assert not (out / "decisions.jsonl").exists()
```

- [ ] Chạy `python -m pytest tests/test_vi_meta_gemma4_trial.py -q`; xác nhận thiếu module.
- [ ] Tạo lệnh `python -m scripts.vi_meta.gemma4_trial` có chế độ mặc định chỉ kiểm đầu vào, cờ `--execute` riêng cho máy thuê. Kiểm tra danh sách mới từ 4 shard với lịch sử wiki100 đến v4, audit và provenance trước GPU. Ghi báo cáo, ứng viên và mẫu 50 bài theo seed 42 dưới `v4_inventory/wiki100_v5/gemma4_bf16/`. Dừng trước KL.
- [ ] Ghi hướng dẫn môi trường riêng, xác nhận ngân sách, đo VRAM/thời gian, dừng máy, duyệt 48/50 và quy trình lấy mẫu production riêng. Phân biệt số liệu QAT, kế hoạch BF16 và blocker teacher.
- [ ] Chạy `python -m pytest -q`, `git diff --check`; ghi số test và mọi giới hạn môi trường. Kiểm tra file cấu hình nền và các file khóa không đổi.
- [ ] Commit cục bộ: `feat: isolate Gemma 4 Wikipedia trial and document GPU checks`.

## Sau triển khai

- [ ] Chỉ sau khi người dùng xác nhận ngân sách và dữ liệu hợp lệ: chạy thử BF16 trên 100 bài, báo chi phí và kết quả thực đo, dừng máy.
- [ ] Chờ kiểm duyệt độc lập. Không thay phiếu production bằng kết quả thử nghiệm.
