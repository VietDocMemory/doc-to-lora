# ViD2L v4: kiểm tra trước khi training

## Trạng thái CPU ngày 24/12/2026

Nhánh `vn`, commit nền `57252c2`. Các SHA đầy đủ nằm trong [cấu hình v4](../configs/vi_meta_v4.json). Chưa chạy teacher thật, cập nhật trọng số hoặc thuê GPU.

- [x] Đối chiếu VietDoc `b927695`, bao gồm 9 Parquet cũ; kiểm tra `trainer_state.json` pilot để đối chiếu lịch sử.
- [x] Tải `args.yaml` và checkpoint Qwen `checkpoint-20000` của SakanaAI `7514da3`; SHA-256 trọng số khớp `6438b46c828dd3b5f88f21add0f7f5cacc7994d47bf15eda266786a506044591`.
- [x] Kiểm kê 28 tệp đầu vào theo cấu hình gốc và ánh xạ 772 tài liệu LooGLE gốc. Giữ bản dịch đang chạy ngoài lượt thử.
- [x] Dựng Raw smoke từ `vietdoc_meta_reference`, loại VIMQA, giữ QA ViBidLQA có bằng chứng và tối đa 8 câu mỗi ngữ cảnh train.
- [x] Đối chiếu 6.778 hàng test của bảy bộ phân tầng theo nội dung chuẩn hóa và cửa sổ 70/45 từ. Áp dụng thêm kiểm tra 45 từ cho cả Small/Medium; loại 63 QA thuộc 4 nhóm từ tập ứng viên validation trước khi lấy mẫu.
- [x] Dựng hai lần; SHA-256 của cả 6 tệp dữ liệu trùng nhau. Bản sao `data/raw_datasets/vi_meta/v4_smoke.zip` chứa thư mục `v4_smoke/` cùng manifest và báo cáo. Giải nén vào `data/raw_datasets/vi_meta/` trên máy GPU, không đưa ZIP vào Git.
- [x] Kiểm tra đọc lại Parquet, packing, collator, KL và lan truyền ngược trên CPU với phân phối kiểm thử.
- [x] Giải nén ZIP vào thư mục tạm, dùng tokenizer Qwen và loader thật với đáp án tham chiếu cùng Top-16 mô phỏng. Giữ đủ 628 QA train và 32 QA validation; 13.921 nhãn khớp 13.921 vị trí phân phối, chunk dài nhất 473 token. Không lưu các target mô phỏng vào dữ liệu huấn luyện.
- [ ] Chạy Qwen3-4B lấy 50 mẫu teacher, duyệt thủ công.
- [ ] Sinh Top-16 thật, xác nhận preflight, chạy 1 bước rồi tối đa 20 bước.
- [ ] Khôi phục 13 JSONL gốc và khóa bản sao bốn JSONL dịch khi sẵn sàng, trước khi chạy pilot/full.

| Phần smoke | QA tham chiếu | Ngữ cảnh | Nhóm |
|---|---:|---:|---:|
| Train | 628 | 100 | 7 |
| Validation | 32 | 32 | 20 |

Không có nhóm chung giữa hai split. Cả 100 ngữ cảnh train đều vừa một chunk. Đây là phép kiểm tra kỹ thuật có thiên lệch về ngữ cảnh nhiều câu hỏi; không dùng để báo điểm, chọn router hay kết luận về tài liệu dài. Parquet test thiếu ID nhóm gốc, nên kiểm tra nội dung chưa đủ thay cho kiểm toán toàn bộ tài liệu.

### Kiểm kê trước lọc

`data/raw_datasets/vi_meta/v4_inventory/preview.json` đếm riêng từng tệp, trước khi khử trùng liên nguồn, kiểm định bằng chứng và quyền sử dụng. Với Wikipedia và FineWeb2 chỉ xét bài có URL, dài 900–10.000 ký tự. Chưa tự động duyệt nguồn. ViQuAD chưa rõ quyền sử dụng; VIMQA ngoài phạm vi. HVU_QA, Vietnamese_RAG và văn bản chuyên ngành chưa bổ sung vào lượt này.

| Nguồn | Đã xem | Trong khoảng 128–2.048 token |
|---|---:|---:|
| Wikipedia VI, 4 shard | 8.000 | 7.125 |
| FineWeb2 VI, mẫu đầu shard train 000_00000 | 8.000 | 7.236 |
| Domain-ViWikiQA, extraction | 4.217 | 4.217 |
| ViBidLQA | 946 | 475 |
| Tổng | 21.163 | 19.053 |

Các dải 128–256, 257–512, 513–1.024, 1.025–1.536, 1.537–2.048 lần lượt có 804, 7.839, 5.660, 3.061, 1.689 ngữ cảnh. Chưa thể kết luận đủ 15.000 context độc lập. Lượt pilot/full ưu tiên tỷ lệ độ dài; các ước lượng QA theo nguồn phục vụ dự toán chi phí. Preflight v4 yêu cầu tổng QA train sau teacher theo cấp và ít nhất 500 QA validation cho pilot/full. Chưa kiểm chứng khả năng đạt ngưỡng trên dữ liệu thật.

## Chạy thử

Chạy từ gốc repo, `PYTHONPATH=src` (`$env:PYTHONPATH='src'` trên PowerShell). Dùng môi trường `uv` đã cài đúng phụ thuộc. Dữ liệu, checkpoint và cache được giữ ngoài Git.

1. CPU: nếu chưa có `data/raw_datasets/vi_meta/v4_smoke/`, tải VietDoc đúng revision vào `data/raw_datasets/`, lưu tokenizer Qwen đúng revision vào cache rồi chạy `uv run --no-sync python -m scripts.vi_meta.smoke`. Nếu đã có snapshot, dùng lại nguyên thư mục. Không chạy lại trên snapshot đã khóa.
2. Chuyển nguyên thư mục `v4_smoke/` sang cùng đường dẫn trên máy Linux GPU được duyệt. Dùng cùng commit code, tokenizer đã cache, `qwen_4b_d2l/args.yaml` và `qwen_4b_d2l/checkpoint-20000/pytorch_model.bin`. Giữ teacher và preflight trên cùng máy để chữ ký mã nguồn nhất quán.
3. Sinh mẫu bằng lệnh dưới; smoke sử dụng câu hỏi gốc, bỏ qua bước sinh Qwen3-14B. Teacher Qwen3-4B sinh tối đa 128 token, nhiệt độ 0, Top-16.

```bash
export PYTHONPATH=src
uv run --no-sync python -m scripts.vi_meta.distill --run v4_smoke --mode sample
```

Giữ nguyên `teacher/sample_targets.jsonl` và `teacher/sample_targets.receipt`. Bước mở rộng kiểm tra mã băm và dùng lại tensor của các câu đã duyệt. Nếu preflight chạy lại, YAML cũ được chuyển thành `train.yaml.previous`; chỉ dùng `train.yaml` vừa xuất khi kiểm tra thành công.

4. Duyệt `teacher/sample.jsonl` theo bằng chứng và đáp án. Trong `teacher/decisions.jsonl`, mỗi dòng có `id`, `signature` từ mẫu, `reviewer`, `ok`, `leak` dạng boolean và `reason` nếu loại. Cần ít nhất 48/50 đạt và không rò rỉ. Phiếu duyệt không thay thế bộ lọc khớp đáp án sau chuẩn hóa. Sai khác cách diễn đạt vẫn bị loại; xem `teacher/cache/` và `rejected.json` trước khi sửa quy tắc.
5. Sau khi duyệt chi phí, đặt `HOURLY` theo giá GPU mỗi giờ. Dừng khi bất kỳ lệnh nào lỗi. Chỉ chạy trainer sau khi **preflight của chính lượt đó** trả `ready: True`. Thiếu `teacher_report` trước bước mở rộng là bình thường.

```bash
set -e
uv run --no-sync python -m scripts.vi_meta.distill --run v4_smoke --mode expand --hourly "${HOURLY:?}"
uv run --no-sync python -m scripts.vi_meta.preflight --run v4_smoke --steps 1
uv run --no-sync python train.py --config=data/raw_datasets/vi_meta/v4_smoke/train.yaml
```

6. Kiểm tra KL hữu hạn và dương, gradient hypernetwork, base và encoder đóng băng, validation có target và VRAM. Nếu đạt, chạy lại preflight với `--steps 20` và khởi động lượt mới từ SakanaAI. Smoke tắt lưu checkpoint và đẩy lên Hub. Cần ít nhất 500 QA train được teacher giữ và validation không rỗng. Không hạ ngưỡng tự động khi trượt.

## Chuẩn bị lượt lớn

Sau khi khôi phục benchmark, dùng `scripts.vi_meta.inventory --offline --run v4_inventory --translation <thư_mục_bản_sao_đã_khóa>` qua `uv run --no-sync python -m`. Cần cache shard FineWeb2 đã khóa trong `scripts/vi_meta/v4.py`. `python -m scripts.vi_meta.v4 --level preview` chỉ đếm; `--level pilot` hoặc `--level full` yêu cầu manifest đã kiểm định. Các run tương ứng là `v4_pilot`, `v4_full`. Duyệt xuất xứ từng bài trước bước `generate`; tiếp tục quy trình duyệt mẫu trong [hướng dẫn](vi-meta-training.md) với Qwen3-14B, sau đó mới chạy teacher và preflight theo tên run. Không xuất bản dữ liệu thử.
