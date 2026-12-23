# VietDoc Meta-Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chuẩn bị dữ liệu train và validation tiếng Việt có thể kiểm toán trên CPU, kèm công cụ sinh câu hỏi, distillation và cấu hình tiếp tục huấn luyện cho lần chạy GPU sau.

**Architecture:** Mỗi bước đọc một bản chụp có manifest, ghi kết quả ra thư mục riêng rồi kiểm tra trước khi chuyển bước. CLI CPU tạo kho QA tham chiếu và hàng đợi; CLI GPU dùng cùng định danh để ghép kết quả, kiểm duyệt và xuất dữ liệu KL. Dùng loader, packing, collator và trainer hiện có.

**Tech Stack:** Python, JSONL, Parquet, bộ tách token Qwen, các mô-đun `ctx_to_lora.data`, backend sinh của dự án và pytest.

**Spec:** [Thiết kế đã duyệt](../specs/2026-12-23-vietdoc-meta-training-design.md)

## Global Constraints

- Chỉ thực thi trên CPU. Không chạy mô hình sinh, mua GPU, upload, sửa dự án dịch, benchmark hoặc trọng số gốc. Chỉ nghiên cứu phi thương mại; xác minh quyền riêng cho từng nguồn.
- Chạy tại gốc repo, đặt `PYTHONPATH=src`. Dữ liệu cục bộ trong `data/raw_datasets/vi_meta/<run>/` và `data/raw_datasets/self_gen/Qwen/Qwen3-4B-Instruct-2507/vi_meta_<run>/`. Git chỉ lưu mã, cấu hình, tài liệu và thống kê tổng hợp.
- Seed 42. Mục tiêu sau duyệt teacher, trước packing: 45.000 QA tự sinh thường, 20.000 ViQuAD2.0, 15.000 VIMQA, 4.000 ViBidLQA, 3.000 Domain-ViWikiQA, 13.000 QA suy luận tự sinh. Validation có nhãn gốc, tối đa 1.000 QA. Thiếu thì báo, không nhân bản hoặc tự đổi chỉ tiêu.
- Mọi bước lưu SHA-256, revision nguồn/model, phiên bản prompt và thông số liên quan; ghi tạm rồi đổi tên, chỉ tiếp tục từ shard có checksum và đầu vào khớp. Dữ liệu mô phỏng chỉ tồn tại trong thư mục test tạm.
- Không dùng LooGLE để train, validation hoặc chỉnh ngưỡng. Không huấn luyện router hay viết evaluator toàn văn ở giai đoạn này.

## Review Focus

1. Bản dịch đổi tên hoặc thiếu context vẫn phải truy về cùng tài liệu gốc qua task, ID và hash; thiếu đầu vào bắt buộc chỉ cho phép báo cáo tạm.
2. Một đoạn dùng chung nối nhiều nhóm và đoạn trùng xuyên ranh giới cửa sổ phải loại được cả nhóm, kể cả pilot.
3. Context vừa chạm giới hạn sau định dạng hoặc mất một trong hai bằng chứng không được cắt âm thầm.
4. Duyệt thiếu mẫu, đổi prompt hoặc khôi phục shard dở dang không được mở khóa sinh hàng loạt.
5. Sai một vị trí EOS, nhầm logits với log-xác suất hoặc validation thiếu teacher phải bị phát hiện trước khi train.

---

## Tệp và thứ tự phụ thuộc

Tạo gói `scripts/vi_meta/`. `inventory.py` và `sources.py` khóa dữ liệu; `split.py` xử lý nhóm; `prepare.py` xuất dữ liệu CPU. `review.py` và `generate.py` quản lý sinh QA; `distill.py` tạo mục tiêu teacher; `preflight.py` kiểm tra tích hợp. Mỗi CLI chạy bằng `python -m scripts.vi_meta.<tên_mô_đun>`. Các giao diện dưới đây dùng `Path` cho thư mục và `dict` cho bản ghi JSON. Thực hiện lần lượt 1–6; bước 3 bàn giao được độc lập trước GPU.

### Task 1: Kiểm kê và khóa phiên bản

**Files:** Tạo `scripts/vi_meta/__init__.py`, `scripts/vi_meta/inventory.py`, `configs/vi_meta_sources.json`, `tests/test_vi_meta_inventory.py`.

**Interfaces:** `snapshot(root: Path, sources: dict, translation: Path) -> dict` trả `files`, `loogle_keys`, `missing`, `unverified`, `ready`; `write_shard(path: Path, rows: list[dict], signature: str) -> str` trả checksum.

- [ ] **1.** Viết `test_inventory_blocks_incomplete_snapshot`: `assert not missing_original["ready"] and not unverified_pilot["ready"]`. Trong `test_shared_task_aliases`, `assert len(keys_for_same_text) == 1` dù hai task khác tên và một bản dịch thiếu context.
- [ ] **2.** Chạy `python -m pytest -q tests/test_vi_meta_inventory.py`; xác nhận lỗi thiếu module.
- [ ] **3.** Khai báo 13 split từ report `6e35130`, JSONL và 10 Parquet `vi_data` (viquad_only 3, full 2, ViLongMultiHop 1, ViLongSingleHop 1, ViProbe 3), split gốc của các nguồn, revision, giấy phép, trạng thái xác minh tiếng Việt và bằng chứng lịch sử pilot. Xác thực số QA, checksum đã ghim, vai trò split; không suy ra lịch sử pilot chỉ từ tên tệp. Cho phép `--offline` và `--fetch` tải riêng tệp dữ liệu thiếu theo revision đã khóa.
- [ ] **4.** Viết `snapshot` và `write_shard`. Đọc bản sao ổn định của ID bản dịch, kiểm tra hash trước/sau; đối chiếu `bigai-nlco/LooGLE` theo `data/{task}.jsonl`, `task,id,doc_id`, URL và SHA-256 UTF-8 của context gốc như `translate.py`. Kiểm tra số dòng 1.101/1.951/2.880/516 cho LongDep QA/ShortDep QA/Cloze/Summarization và 772 hash. Ghi `manifest.json` cùng lý do bị chặn; không dùng ID dịch để suy ra đủ nguồn.
- [ ] **5.** Chạy lại test, yêu cầu PASS. Chạy `python -m scripts.vi_meta.inventory --offline --run v1 --translation ../loogle-vi-work/loogle-vi`; kiểm tra từng tệp thiếu được liệt kê, không ghi vào thư mục dịch.
- [ ] **6.** `git add scripts/vi_meta/__init__.py scripts/vi_meta/inventory.py configs/vi_meta_sources.json tests/test_vi_meta_inventory.py` rồi `git commit -m "Inventory Vietnamese training and holdout snapshots"`.

### Task 2: Nguồn QA và chống rò rỉ

**Files:** Tạo `scripts/vi_meta/sources.py`, `scripts/vi_meta/split.py`, `tests/test_vi_meta_split.py`.

**Interfaces:** `candidates(manifest: dict) -> Iterable[dict]` trả `id,source,source_split,doc_keys,kind,context,question,reference,evidence,role`; `partition(rows: Iterable[dict], seed: int = 42) -> dict` trả `train,validation,queue,rejected` kèm `group_id,pilot_seen,reason`. `audit_windows(parts: dict) -> dict` áp dụng lại đối chiếu khi đổi context.

- [ ] **1.** Viết `test_transitive_holdout_and_pilot`: `assert not kept_ids.intersection({"a","b","c"}) and not pilot_ids.intersection(val_ids)`. `test_rendered_overlap`: `assert rejected_widths == {("tiny",45),("stress",45),("validation",70)}`; thêm đối chứng 44/69 từ không trùng ID. `test_unverified_source_and_original_test`: `assert not train_ids.intersection(blocked_ids)`.
- [ ] **2.** `python -m pytest -q tests/test_vi_meta_split.py` phải lỗi thiếu module.
- [ ] **3.** Viết adapter theo `scripts/tiered_sources.py` và `scripts/prepare_vi_datasets.py`, giữ split trước khi lọc. Chỉ lấy train có đáp án và bằng chứng; giữ cả đoạn hỗ trợ VIMQA, khóa theo tên bài Wikipedia và theo văn bản + điều luật ViBidLQA. Lấy bài Wikipedia tiếng Việt có ID/revision, giấy phép và nguồn gốc đã duyệt cho hai hàng đợi riêng. Ghi lý do cách ly khi thiếu thông tin. Nạp mọi holdout trước kể cả QA không có nhãn.
- [ ] **4.** Viết `partition` và `audit_windows`: nối liên thông theo khóa, context chuẩn hóa và `passage_fingerprints` của repo. Nhóm dính holdout bị loại; pilot chỉ được train; chọn validation theo nhóm chưa thấy, không tách nhóm để đạt 1.000. Loại cặp trùng sau chuẩn hóa trên toàn bộ nguồn. Cố định thứ tự bằng seed và ID. Bất kỳ nhóm nghi liên quan LooGLE chưa xác minh đều cách ly.
- [ ] **5.** Chạy lại test, yêu cầu PASS cả khi đảo thứ tự đầu vào: `assert partition(rows) == partition(reversed(rows))`.
- [ ] **6.** `git add scripts/vi_meta/sources.py scripts/vi_meta/split.py tests/test_vi_meta_split.py` rồi `git commit -m "Separate Vietnamese training groups from protected evidence"`.

### Task 3: Xuất tập tham chiếu và hàng đợi CPU

**Files:** Tạo `scripts/vi_meta/prepare.py`, `tests/test_vi_meta_prepare.py`, `docs/vi-meta-training.md`.

**Interfaces:** `prepare(manifest: dict, output: Path, tokenizer: object) -> dict` dùng Task 2; xuất `master.jsonl`, `queue.jsonl`, `rejected.jsonl`, `reference/{train,validation}.parquet`, `report.json`. `report` có `status,counts,shortfalls,checksums,leaks`.

- [ ] **1.** Viết `test_formatted_boundary`: `assert fits(8*(512-affix)) and not fits(8*(512-affix)+1)` cho độ dài payload. `test_missing_second_evidence`: `assert lost_id in rejected_ids`. `test_cpu_roundtrip`: `assert train_prompts == [2] and val_prompts == [1,1] and not queue_ids.intersection(qa_ids)`. `test_provisional`: `assert report["status"] == "provisional" and not reference_dir.exists()`.
- [ ] **2.** `python -m pytest -q tests/test_vi_meta_prepare.py` phải lỗi thiếu module.
- [ ] **3.** Áp dụng định dạng context Qwen của loader, `chunk_counts` và `split_context` với affix thật. Dựng cửa sổ trong cùng tài liệu, giữ đủ bằng chứng và thứ tự; loại mẫu không vừa. Gọi `audit_windows` trên cả hàng đợi. Ghi độ dài, min chunk, nhóm, bằng chứng, trạng thái và provenance vào JSONL; Parquet có `context,prompts,responses`. Đọc lại tất cả tệp và đối chiếu ID qua bảng ánh xạ trước khi công nhận.
- [ ] **4.** Xuất thống kê theo nguồn, số nhóm/context/QA, độ dài, chunk tối thiểu, pilot, loại trừ và mức thiếu. Khi chưa đủ manifest chỉ ghi kiểm kê tạm; giữ số teacher và số QA sau packing ở trạng thái chưa đo. Viết hướng dẫn chạy CPU, cách bổ sung bản chụp và phân biệt các trạng thái.
- [ ] **5.** Chạy lại test yêu cầu PASS. Chạy `python -m scripts.vi_meta.prepare --run v1` hai lần với cùng đầu vào, so sánh checksum dữ liệu và thống kê; ghi rõ trở ngại nếu chưa đủ đầu vào thật.
- [ ] **6.** `git add scripts/vi_meta/prepare.py tests/test_vi_meta_prepare.py docs/vi-meta-training.md` rồi `git commit -m "Prepare Vietnamese reference QA and generation queues on CPU"`.

### Task 4: Sinh câu hỏi và duyệt mẫu

**Files:** Tạo `scripts/vi_meta/review.py`, `scripts/vi_meta/generate.py`, `tests/test_vi_meta_review.py`; cập nhật `docs/vi-meta-training.md`.

**Interfaces:** `review_batch(rows: list[dict], stage: str, signature: str) -> list[dict]`; `approved(sample: list[dict], decisions: list[dict], signature: str) -> bool`; `generate(queue: list[dict], backend: Callable, output: Path) -> list[dict]` trả cùng kiểu QA Task 2, thêm `prompt_revision,review_status`.

- [ ] **1.** Viết `test_review_threshold`: `assert accepted(48,50) and not accepted(47,50) and not accepted(9,10)`. `test_stale_review`: `assert not any([missing_id,changed_prompt,duplicate_vote,leaked])` với từng biến là kết quả `approved`. `test_two_pass_resume`: `assert calls == [5,5] and resumed_calls == [] and broken_shard_regenerated`.
- [ ] **2.** `python -m pytest -q tests/test_vi_meta_review.py` phải lỗi thiếu module.
- [ ] **3.** Dùng seed 42 lấy tối đa 50 mỗi loại câu hỏi hoặc mỗi nguồn teacher. Yêu cầu đúng ID, chữ ký đợt, người duyệt, nhãn và lý do lỗi; không nhận nhóm rỗng, thiếu phiếu, rò rỉ hoặc dưới 95% trong bất kỳ nhóm nào. Xuất dự toán ứng viên và chi phí theo tỷ lệ đạt, thời gian đo và đơn giá người chạy nhập.
- [ ] **4.** Viết CLI `--mode sample|expand`, kiểm tra manifest và duyệt trước khi nạp GPU. Sinh bằng Gemma-3-12B-IT theo revision được phép, hai lượt 5 câu, đưa QA lượt đầu vào lượt sau, đối chiếu trích dẫn, kiểm tra phép tính từ toán hạng và phép toán cho phép, cách ly câu trùng hoặc mơ hồ. Lưu câu trả lời để kiểm tra, giữ riêng khỏi đầu vào teacher. Dùng shard Task 1, kiểm thử bằng backend giả lập.
- [ ] **5.** Chạy lại test yêu cầu PASS; `python -m scripts.vi_meta.generate --help` phải chạy không nạp mô hình. Ghi quy trình người duyệt và chạy lại mẫu vào hướng dẫn.
- [ ] **6.** `git add scripts/vi_meta/review.py scripts/vi_meta/generate.py tests/test_vi_meta_review.py docs/vi-meta-training.md` rồi `git commit -m "Gate Vietnamese question generation on reviewed samples"`.

### Task 5: Teacher Qwen và Parquet distillation

**Files:** Tạo `scripts/vi_meta/distill.py`, `tests/test_vi_meta_distill.py`; cập nhật `docs/vi-meta-training.md`.

**Interfaces:** `encode_pair(qa: dict, backend: Callable, tokenizer: object) -> dict`; `validate_targets(row: dict, vocab_size: int) -> None`; `distill(run: Path, mode: str, backend: Callable) -> dict` xuất `train/*.parquet`, `validation/*.parquet` dưới `self_gen` và bảng ID, trạng thái duyệt ngoài glob train.

- [ ] **1.** Viết `test_teacher_alignment`: `assert end == len(ids) and end-start == len(values) == len(indices) and all(len(v)==16 for v in values)`; `assert context_marker not in student_prompt and context_marker in teacher_prompt`. `test_bad_targets` yêu cầu `ValueError` với lệch EOS, NaN, giá trị dương, tổng xác suất lớn hơn 1 ngoài sai số, ID trùng hoặc vượt vocab, đáp án rỗng. `test_count_after_review`: `assert report["approved_train"] == 2 and report["validation"] == 1` cho ba train có một câu bị loại.
- [ ] **2.** `python -m pytest -q tests/test_vi_meta_distill.py` phải lỗi thiếu module.
- [ ] **3.** Sinh một câu trả lời Qwen nhiệt độ 0 cho từng QA đã qua lọc, không đưa đáp án gốc vào prompt. Bám `data/self_generate_qa.py` và `get_labels_from_input_ids`: giữ cùng tập vị trí response và log-xác suất kể cả quy ước token kết thúc, không thêm padding sau `end`; lưu ID top 16 và log-xác suất tính trên toàn từ vựng, không chuẩn hóa lại top 16. Kiểm tra đúng ID từng bước với đầu ra backend giả lập.
- [ ] **4.** Cách ly câu sai, thiếu dẫn chứng hoặc cần duyệt; áp dụng Task 4 cho teacher. Chọn đúng quota từ cặp hợp lệ trước packing, ghi thiếu hụt và trạng thái chưa đạt nếu thiếu. Ghi 5 cột `ctx_ids,input_ids,response_start_end,logprobs_vals,logprobs_indices`, nhóm train theo context, validation một QA/dòng có teacher riêng để đo loss. Giữ validation tham chiếu độc lập để chấm QA, báo độ bao phủ. Đọc lại và kiểm tra mọi shard; khóa cache theo split, tokenizer, template, model, prompt và hash dữ liệu.
- [ ] **5.** Chạy lại test yêu cầu PASS; `python -m scripts.vi_meta.distill --help` chạy CPU. Ghi lệnh GPU và điều kiện dừng ở chế độ mẫu.
- [ ] **6.** `git add scripts/vi_meta/distill.py tests/test_vi_meta_distill.py docs/vi-meta-training.md` rồi `git commit -m "Export aligned Qwen top-16 distillation targets"`.

### Task 6: Kiểm thử tích hợp và cấu hình continued meta-training

**Files:** Tạo `configs/qwen_4b_d2l_vi_meta.yaml`, `scripts/vi_meta/preflight.py`, `tests/test_vi_meta_integration.py`; cập nhật `src/ctx_to_lora/data/collator.py:31-62` nếu kiểm thử phát hiện mất target validation; hoàn thiện `docs/vi-meta-training.md`.

**Interfaces:** `preflight(run: Path, config: Path) -> dict` trả `ready,blockers,packed_qa,chunk_histogram,token_counts`. CLI `--run v1` chỉ kiểm tra; xuất cấu hình chạy riêng khi đã có ngân sách bước và xác minh trọng số.

- [ ] **1.** Viết `test_packed_targets`: `assert n_labels == n_teacher_positions and packed_qa == expected_qa and max(chunk_sizes) <= 512`. `test_preflight_blocks_invalid_run`: `assert not any([no_val_teacher,wrong_revision,missing_weights,stale_cache,unreviewed])` với từng biến là `ready`. `test_config`: `assert sum(weights.values()) == 1 and weights[2] == 0.125 and not push_to_hub`.
- [ ] **2.** `python -m pytest -q tests/test_vi_meta_integration.py` phải lỗi thiếu module.
- [ ] **3.** Kế thừa kiến trúc pilot: Qwen3-4B-Instruct-2507, rank 8, `down_proj`, 9 block, 8 latent queries. Dùng local `pilot/checkpoint-3000/pytorch_model.bin` đã đối chiếu revision và checksum với `namviet157/qwen-4b-d2l-vietnamese`, optimizer mới, không resume, KL bật, strict chunk 512 × 8, trọng số 0,5/0,125/6 × 0,0625, hai giới hạn packing 6.144, tích lũy 11. Trỏ đến glob train và validation Task 5; vô hiệu hóa upload và báo cáo ngoài. Không chốt bước train trước thử GPU.
- [ ] **4.** Chạy fixture KL qua loader `processing.py`, `pack` cho train và `flatten_if_not_packed` thật cho cả hai split trên CPU. `test_eval_preserves_targets` yêu cầu shape hai trường log-xác suất và ID đều là `(1, n_labels, 16)` cho hai câu khác độ dài, vẫn đúng khi chỉ có một token. Nếu mất target, nối các hàng teacher theo thứ tự nhãn ở nhánh eval, giữ nguyên hành vi cho batch CE không có teacher. Đối chiếu số QA và histogram chunk; chặn validation KL thiếu teacher vì `DistillationTrainer` trả 0. Kiểm tra checkpoint cục bộ và kiến trúc, chưa kiểm chứng thì ghi blocker. Báo riêng kiểm tra chưa chạy nếu môi trường thiếu phụ thuộc.
- [ ] **5.** Chạy `python -m pytest -q`, `git diff --check` và `python -m scripts.vi_meta.preflight --run v1`; yêu cầu test xanh, diff sạch, trạng thái phản ánh đúng dữ liệu thật. Hướng dẫn GPU sau phê duyệt: thử nạp trọng số, loss hữu hạn, gradient hypernetwork, base đóng băng, xác nhận số token/batch và dự toán trước chọn bước. Ghi quy tắc đánh giá cùng tài liệu với Full Context/RAG/D2L/hybrid, hai checkpoint đối chứng và LooGLE-VI toàn văn đã hậu kiểm theo ShortDep/LongDep; cấm chọn cửa sổ từ đáp án.
- [ ] **6.** `git add configs/qwen_4b_d2l_vi_meta.yaml scripts/vi_meta/preflight.py tests/test_vi_meta_integration.py docs/vi-meta-training.md src/ctx_to_lora/data/collator.py` rồi `git commit -m "Check Vietnamese KL batches and continued training configuration"`.
