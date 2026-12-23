# VietDoc Meta-Training v1

Tại thư mục gốc, đặt `PYTHONPATH=src`. CPU cần Python, PyArrow, huggingface-hub, Jinja2, Transformers, PyYAML và tokenizer Qwen đúng revision trong `configs/vi_meta_sources.json`. Chỉ tải tệp tokenizer nếu máy chưa có. Dùng môi trường riêng cho GPU theo dự án.

```powershell
$env:PYTHONPATH='src'
python -m scripts.vi_meta.inventory --offline --run v2 --translation ../loogle-vi-work/loogle-vi
python -m scripts.vi_meta.inventory --fetch --run v2 --translation ../loogle-vi-work/loogle-vi
python -m scripts.vi_meta.prepare --run v2
```

`--fetch` chỉ cần khi thiếu dữ liệu nguồn. Kiểm tra `manifest.json` trong `data/raw_datasets/vi_meta/v2/`. 13 JSONL benchmark và 9 Parquet cũ cần khôi phục đúng bản theo `configs/vi_meta_local.json`. Giữ một bản sao ổn định của bốn JSONL dịch trước khi khóa nếu dịch còn chạy. Khi thay đổi đầu vào, tạo run mới. `provisional` chỉ có kiểm kê. `cpu_only` có `master.jsonl`, `reference/` (Parquet + ID theo hàng), `queue.jsonl`, `rejected.jsonl` và thống kê trong `report.json`. `shortfalls` ở đây so sánh mục tiêu với QA tham chiếu có sẵn; chưa tính teacher.

Chỉ dùng cho nghiên cứu phi thương mại. Xem `research_basis` và thông tin giấy phép trong cấu hình, ghi công từng nguồn. ViQuAD được dùng đối chiếu pilot; chỉ thêm vào `research_basis` sau khi xác nhận điều kiện sử dụng. Wikipedia chọn tối đa 2.000 bài mỗi shard theo thứ tự dump, dài 900–10.000 ký tự. Hàng đợi cần xác nhận nguồn gốc trước khi sinh. Giữ URL và lịch sử tác giả. Không công bố lại dữ liệu hoặc checkpoint khi chưa kiểm tra quyền.

## Sinh và duyệt (chỉ chạy GPU khi được phép)

Trong thư mục run, lập `provenance.jsonl` gồm `id` từ queue, `native_vi: true`, `reviewer`, `basis` chỉ cho bài đã xác minh nguồn. Không tự động chấp nhận bài dịch. Kiểm tra quyền truy cập Gemma trước khi chạy `python -m scripts.vi_meta.generate --run v2 --mode sample`.

Đọc `questions/sample.jsonl`, kiểm tra độ rõ, đáp án, trích dẫn và rò rỉ. Tạo `questions/decisions.jsonl` mỗi dòng có `id`, `signature` sao từ mẫu, `reviewer`, `ok` và `leak` kiểu boolean, `reason` bắt buộc khi loại. Duyệt tối đa 50 câu mỗi nhóm, từng nhóm đạt ≥95%, không rò rỉ. Mẫu trượt: sửa prompt hoặc dữ liệu và sinh mẫu mới, không sửa phiếu để vượt kiểm tra. Sau khi duyệt, thay `--mode sample` bằng `--mode expand --hourly <giá_mỗi_giờ>`. `estimate.json` là ước lượng theo thời gian của lượt mẫu, chịu ảnh hưởng của khởi động và cache. Không đưa tệp review vào Git.

## Teacher Qwen

Sau khi đã có QA tự sinh được duyệt, chạy `python -m scripts.vi_meta.distill --run v2 --mode sample`. Dùng quy trình duyệt trên cho `teacher/` theo từng nguồn, so đáp án teacher với dẫn chứng và đáp án gốc. Chỉ dùng `--mode expand --hourly <giá_mỗi_giờ>` sau khi đạt ngưỡng. Đáp án khác tham chiếu sau chuẩn hóa bị loại kể cả khi là cách diễn đạt tương đương; lưu ID để xem lại. Teacher nhận context, student chỉ nhận câu hỏi kèm chỉ dẫn và prefix đáp án. Giữ token kết thúc cùng phân phối dự đoán tương ứng. Không chuẩn hóa lại top 16.

Parquet KL và báo cáo thực tế nằm trong `data/raw_datasets/self_gen/Qwen/Qwen3-4B-Instruct-2507/vi_meta_v2/`. So sánh `validation` với `reference_validation` để thấy độ bao phủ. QA tham chiếu dùng cho chấm điểm độc lập. Thiếu quota hoặc thiếu validation thì chưa sẵn sàng huấn luyện. Cache chứa tài liệu nên phải giữ cục bộ.

## Kiểm tra trước huấn luyện

`python -m scripts.vi_meta.preflight --run v2` liệt kê điều kiện còn thiếu. Mã thoát 2 biểu thị chưa đủ điều kiện. Sao chép checkpoint `namviet157/qwen-4b-d2l-vietnamese` theo revision đã khóa về `pilot/checkpoint-3000/pytorch_model.bin`. Kiểm tra checksum trước khi nạp. Bản mẫu `configs/qwen_4b_d2l_vi_meta.yaml` chưa chốt `max_steps`, không đưa trực tiếp cho trainer.

Khi có GPU được phép và đã đạt quota, dùng `--steps 1` để xuất `data/raw_datasets/vi_meta/v2/train.yaml` cho chạy thử `train.py`. Xác nhận tương thích kiến trúc, loss hữu hạn, gradient ở hypernetwork, base và context encoder đóng băng, validation có target. Kiểm tra phân phối chunk thực, số token mỗi bước, chi phí và VRAM trước khi chốt `--steps N`. Khởi tạo optimizer mới. Không dùng bước thử để báo điểm.

Đánh giá trên cùng tài liệu với Full Context, RAG, D2L và hybrid. Giữ cả checkpoint gốc 20000 và pilot 3000 làm đối chứng. Chỉ đánh giá LooGLE-VI đã hậu kiểm đủ ngữ cảnh, báo riêng độ bao phủ ShortDep/LongDep, độ dài, loại truy vấn, số đoạn dẫn chứng, điểm QA, độ trễ và chi phí. Không chọn cửa sổ theo đáp án, không chọn ngưỡng theo test. Tài liệu vượt 8 chunk cần quy trình đánh giá toàn văn riêng.
