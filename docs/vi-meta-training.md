# VietDoc Meta-Training v1

Tại thư mục gốc, đặt `PYTHONPATH=src`. CPU cần Python, NumPy, PyArrow, huggingface-hub, Jinja2, Transformers, PyYAML và tokenizer Qwen đúng revision trong `configs/vi_meta_sources.json`. Chỉ tải tệp tokenizer nếu máy chưa có. Dùng môi trường riêng cho GPU theo dự án. `v3` là tên lần dựng cục bộ cho thiết kế v1.

```powershell
$env:PYTHONPATH='src'
python -m scripts.vi_meta.inventory --offline --run v3 --translation ../loogle-vi-work/loogle-vi
python -m scripts.vi_meta.inventory --fetch --run v3 --translation ../loogle-vi-work/loogle-vi
python -m scripts.vi_meta.prepare --run v3
```

`--fetch` chỉ cần khi thiếu dữ liệu nguồn hoặc `trainer_state.json` của pilot. Kiểm tra `manifest.json` trong `data/raw_datasets/vi_meta/v3/`. 13 JSONL benchmark và 9 Parquet cũ cần khôi phục đúng bản theo `configs/vi_meta_local.json`. Giữ một bản sao ổn định của bốn JSONL dịch trước khi khóa nếu dịch còn chạy. Khi thay đổi đầu vào, tạo run mới. `provisional` chỉ có kiểm kê. `cpu_only` có `master.jsonl`, `reference/` (Parquet + ID theo hàng), `queue.jsonl`, `rejected.jsonl` và thống kê trong `report.json`. `shortfalls` ở đây so sánh mục tiêu với QA tham chiếu có sẵn; chưa tính teacher.

Bộ lọc nối nhóm theo ID và nội dung chuẩn hóa; xét mọi cửa sổ 70 từ, riêng đối chiếu Tiny/Stress dùng thêm 45 từ. Chỉ mục tạm chia trên đĩa để hạn chế RAM, cần vài GB dung lượng trống. Hash trùng sẽ nối nhóm theo hướng thận trọng. Toàn bộ bốn task LooGLE và bản dịch hiện có đều giữ riêng, gồm cả những hàng đã từng nằm trong EnDoc train.

Chỉ dùng cho nghiên cứu phi thương mại. Xem `research_basis` và thông tin giấy phép trong cấu hình, ghi công từng nguồn. ViQuAD được dùng đối chiếu pilot; chỉ thêm vào `research_basis` sau khi xác nhận điều kiện sử dụng. Wikipedia chọn tối đa 2.000 bài mỗi shard theo thứ tự dump, dài 900–10.000 ký tự. Hàng đợi cần xác nhận nguồn gốc trước khi sinh. Giữ URL và lịch sử tác giả. Không công bố lại dữ liệu hoặc checkpoint khi chưa kiểm tra quyền.

### Giới hạn của các nguồn đã khóa

| Nguồn train gốc | Dòng | Cặp duy nhất có đáp án trước lọc bằng chứng | Mục tiêu sau teacher |
|---|---:|---:|---:|
| ViQuAD2.0 | 28.454 | 19.238 | 20.000 |
| VIMQA | 8.041 | 8.041 | 15.000 |
| ViBidLQA | 5.298 | 5.298 | 4.000 |
| Domain-ViWikiQA | 6.074 | 6.073 | 3.000 |

Đếm cặp theo context và question nguyên bản, loại `is_impossible` của ViQuAD. Với VIMQA, nếu nối các câu qua tiêu đề bài hỗ trợ chuẩn hóa, 6.607 câu train cùng nhóm với validation/test VIMQA. Tối đa 1.434 câu còn lại trước khi so với nguồn khác. Chưa thể đạt toàn bộ quota với các phiên bản này. Không bù thiếu bằng bản sao hoặc dùng lại test.

Đối chiếu pilot: [cấu hình](../configs/qwen_4b_d2l_vi_viquad_pilot.yaml) ghi `vi_data/viquad_only/train/data.parquet`; bản cục bộ khớp SHA-256 của [VietDoc tại ebab628](https://huggingface.co/datasets/namviet157/VietDoc/tree/ebab628e56ed1f1291ff1bf51513abcfa0b7bb4a/vi_data/viquad_only/train). [Trainer state](https://huggingface.co/namviet157/qwen-4b-d2l-vietnamese/blob/569517d9732195b2ff5be2e83f2f96b16a1a380b/pilot/checkpoint-3000/trainer_state.json) xác nhận `global_step=3000`; tệp này không chứng minh từng ID đã được lấy mẫu. Vì vậy giữ toàn bộ ViQuAD train ngoài validation.

## Sinh và duyệt (chỉ chạy GPU khi được phép)

Trong thư mục run, lập `provenance.jsonl` gồm `id` từ queue, `native_vi: true`, `reviewer`, `basis` chỉ cho bài đã xác minh nguồn. Không tự động chấp nhận bài dịch. Kiểm tra quyền truy cập Gemma trước khi chạy `python -m scripts.vi_meta.generate --run v3 --mode sample`.

Đọc `questions/sample.jsonl`, kiểm tra độ rõ, đáp án, trích dẫn và rò rỉ. Tạo `questions/decisions.jsonl` mỗi dòng có `id`, `signature` sao từ mẫu, `reviewer`, `ok` và `leak` kiểu boolean, `reason` bắt buộc khi loại. Duyệt tối đa 50 câu mỗi nhóm, từng nhóm đạt ≥95%, không rò rỉ. Mẫu trượt: sửa prompt hoặc dữ liệu và sinh mẫu mới, không sửa phiếu để vượt kiểm tra. Sau khi duyệt, thay `--mode sample` bằng `--mode expand --hourly <giá_mỗi_giờ>`. `estimate.json` là ước lượng theo thời gian của lượt mẫu, chịu ảnh hưởng của khởi động và cache. Không đưa tệp review vào Git.

## Teacher Qwen

Sau khi đã có QA tự sinh được duyệt, chạy `python -m scripts.vi_meta.distill --run v3 --mode sample`. Dùng quy trình duyệt trên cho `teacher/` theo từng nguồn, so đáp án teacher với dẫn chứng và đáp án gốc. Chỉ dùng `--mode expand --hourly <giá_mỗi_giờ>` sau khi đạt ngưỡng. Đáp án khác tham chiếu sau chuẩn hóa bị loại kể cả khi là cách diễn đạt tương đương; lưu ID để xem lại. Teacher nhận context, student chỉ nhận câu hỏi kèm chỉ dẫn và prefix đáp án. Giữ token kết thúc cùng phân phối dự đoán tương ứng. Không chuẩn hóa lại top 16.

Parquet KL và báo cáo thực tế nằm trong `data/raw_datasets/self_gen/Qwen/Qwen3-4B-Instruct-2507/vi_meta_v3/`. So sánh `validation` với `reference_validation` để thấy độ bao phủ. QA tham chiếu dùng cho chấm điểm độc lập. Thiếu quota hoặc thiếu validation thì chưa sẵn sàng huấn luyện. Cache chứa tài liệu nên phải giữ cục bộ.

## Kiểm tra trước huấn luyện

`python -m scripts.vi_meta.preflight --run v3` liệt kê điều kiện còn thiếu. Mã thoát 2 biểu thị chưa đủ điều kiện. Sao chép checkpoint `namviet157/qwen-4b-d2l-vietnamese` theo revision đã khóa về `pilot/checkpoint-3000/pytorch_model.bin`. Kiểm tra checksum trước khi nạp. Bản mẫu `configs/qwen_4b_d2l_vi_meta.yaml` chưa chốt `max_steps`, không đưa trực tiếp cho trainer.

Khi có GPU được phép và đã đạt quota, dùng `--steps 1` để xuất `data/raw_datasets/vi_meta/v3/train.yaml` cho chạy thử `train.py`. Xác nhận tương thích kiến trúc, loss hữu hạn, gradient ở hypernetwork, base và context encoder đóng băng, validation có target. Kiểm tra phân phối chunk thực, số token mỗi bước, chi phí và VRAM trước khi chốt `--steps N`. Khởi tạo optimizer mới. Không dùng bước thử để báo điểm.

Đánh giá trên cùng tài liệu với Full Context, RAG, D2L và hybrid. Giữ cả checkpoint gốc 20000 và pilot 3000 làm đối chứng. Chỉ đánh giá LooGLE-VI đã hậu kiểm đủ ngữ cảnh, báo riêng độ bao phủ ShortDep/LongDep, độ dài, loại truy vấn, số đoạn dẫn chứng, điểm QA, độ trễ và chi phí. Không chọn cửa sổ theo đáp án, không chọn ngưỡng theo test. Tài liệu vượt 8 chunk cần quy trình đánh giá toàn văn riêng.

## Xuất phần tham chiếu có thể chia sẻ

Đặt [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0.txt) dưới tên `LICENSE-Apache-2.0.txt` trong thư mục run rồi chạy `python -m scripts.vi_meta.release --run v3`. Script chỉ ghi cục bộ vào `public/vi_data/vietdoc_meta_reference/`. Giữ thông tin tác giả, thay đổi và giấy phép ViBidLQA (Apache 2.0) và VIMQA (CC BY-NC-SA 4.0) trong thẻ dữ liệu. Bản công khai không chứa QA Domain-ViWikiQA, ViQuAD, tài liệu chờ xác minh, log-xác suất hay nội dung LooGLE. Không dùng trực tiếp cho `use_kl_loss: true`.
