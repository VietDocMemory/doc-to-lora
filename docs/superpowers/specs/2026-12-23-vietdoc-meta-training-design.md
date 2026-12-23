# VietDoc Meta-Training v1 — continued meta-training tiếng Việt

Trạng thái: phương án A và đặc tả đã được duyệt ngày 23/12/2026. Các mốc số lượng là mục tiêu cần kiểm chứng qua kiểm kê.

## Mục tiêu và lựa chọn

Huấn luyện tiếp hypernetwork Doc-to-LoRA trên tài liệu tiếng Việt để so sánh khả năng ghi nhớ với pilot và đo lợi ích của bộ nhớ hybrid theo loại truy vấn trên tài liệu chưa thấy. Giữ nguyên base Qwen/Qwen3-4B-Instruct-2507. Phạm vi: chuẩn bị dữ liệu, cấu hình và quy trình kiểm tra; chưa huấn luyện bộ định tuyến, chạy GPU, tải dữ liệu lên Hub hoặc thay đổi dự án dịch.

| Phương án | Đánh đổi |
|---|---|
| A (đã chọn) | QA sẵn có và tự sinh, distillation KL, dành LooGLE-VI cho đánh giá. Cần GPU để tạo phân phối teacher. |
| B | Học từ đáp án có sẵn bằng cross-entropy, tiết kiệm GPU nhưng thiếu tín hiệu phân phối của teacher. |
| C | Huấn luyện thêm trên một phần LooGLE-VI, có thêm tài liệu dài nhưng mất khả năng đánh giá chuyển giao sang một bộ dữ liệu hoàn toàn giữ riêng. |

[Paper, Phụ lục B và E](https://arxiv.org/html/2602.15902v1) mô tả huấn luyện từ đầu 80k bước một chunk rồi 20k bước nhiều chunk. Ta tiếp tục từ trọng số `namviet157/qwen-4b-d2l-vietnamese/pilot/checkpoint-3000/pytorch_model.bin`, khởi tạo optimizer mới, giữ checkpoint gốc 20000 và pilot làm đối chứng. Không lặp lại 100k bước. Kiểm tra revision, kiến trúc và khả năng nạp trọng số trước khi chạy; dừng nếu không tương thích. Kết quả là biến thể tiếng Việt, khác quy mô, nguồn và ngân sách chunk của bài báo.

## Chỉ tiêu và cách chia

Mục tiêu 100.000 **cặp context–câu hỏi train duy nhất sau khi duyệt đáp án teacher, trước packing**, áp dụng cùng mốc cho từng nguồn. Báo riêng số tài liệu, context và token. Ví dụ, `vietdoc_medium/train` hiện có 15.000 QA nhưng chỉ 756 context thuộc 444 nhóm. Thêm tối đa 1.000 QA validation có đáp án đối chiếu từ nguồn gốc, ưu tiên nhóm chưa dùng trong bất kỳ benchmark nào, tách trước khi sinh. Không tạo test từ train.

| Nguồn train | QA | Quy tắc |
|---|---:|---|
| Tài liệu tiếng Việt gốc, QA tự sinh | 45.000 | Ưu tiên bài Wikipedia tiếng Việt có revision và quyền sử dụng rõ ràng; hai lượt 5 câu/context, lượt sau tránh lặp. |
| ViQuAD2.0/train | 20.000 | Chỉ câu có đáp án; ghi rõ phần pilot đã thấy. |
| nguyenlab/vimqa | 15.000 | Kiểm tra đủ đoạn hỗ trợ, giữ liên kết nhiều bước. |
| ntphuc149/ViBidLQA | 4.000 | Giữ ID văn bản và căn cứ trả lời. |
| HienNGuit/Domain-ViWikiQA | 3.000 | Nhóm theo bài nguồn. |
| QA suy luận tự sinh | 13.000 | Tài liệu tiếng Việt riêng, so sánh, tổng hợp, số học; lưu các đoạn hỗ trợ và kiểm tra lại phép tính. |

Kiểm kê trước khi cam kết số lượng. Chỉ nhận nguồn có quyền sử dụng phù hợp và xuất xứ tiếng Việt xác minh được; cách ly nguồn chưa rõ, ghi giấy phép và nghĩa vụ ghi công từng nguồn. Không dùng bản dịch máy làm train. Không nhân bản để bù thiếu. Báo phần thiếu theo nguồn, đề xuất bù bằng tài liệu mới cùng dạng sau khi duyệt; không tự đổi tỷ lệ. Đếm lại sau khi sinh teacher và sau packing.

## Điều kiện sử dụng và kiểm soát chất lượng

- Phạm vi mặc định là nghiên cứu khóa luận phi thương mại, lưu cục bộ. VIMQA có điều kiện phi thương mại. Kiểm tra riêng quyền dùng mô hình sinh, chia sẻ QA, phân phối dữ liệu dẫn xuất và checkpoint trước khi công bố. Không suy diễn quyền công bố từ quyền nghiên cứu.
- Manifest bắt buộc: 13 split trong `data/tiered_benchmarks/report.json` tại `6e35130` kèm JSONL tương ứng; `vi_data/viquad_only` dùng cho pilot, `full`, `ViLongMultiHop`, `ViLongSingleHop`, `ViProbe` (mọi split đã xuất), validation/test gốc của nguồn được dùng; cả bốn task test LooGLE gốc và bảng ID bản dịch hiện có. Băm từng tệp, ghi revision và vai trò train/giữ riêng; đối chiếu bản pilot với lịch sử huấn luyện. Không cần đợi dịch xong để giữ riêng toàn bộ tài liệu gốc. Nếu thiếu bản bắt buộc hoặc không xác nhận được nguồn pilot, chỉ xuất bản kiểm kê tạm. Cách ly nhóm có liên hệ LooGLE chưa giải quyết, chặn phát hành nếu còn nhóm như vậy trong train hoặc validation.
- Trước mỗi đợt sinh lớn, người làm khóa luận duyệt mẫu ngẫu nhiên phân tầng: 50 câu mỗi loại tự sinh ở bước câu hỏi và 50 đáp án mỗi nguồn ở bước teacher (lấy hết nếu ít hơn). Đề xuất mỗi nhóm đạt ít nhất 95% câu rõ nghĩa, đủ bằng chứng và đúng đáp án khi có; không chấp nhận rò rỉ. Ghi nhãn, lỗi và ID, sửa quy trình rồi lấy mẫu mới nếu trượt. Chưa có người duyệt thì dừng ở mẫu thử. Ước lượng số ứng viên và chi phí theo tỷ lệ đạt thực đo.
- Bàn giao giai đoạn này: chương trình chuẩn bị CPU, script sinh câu hỏi và distillation chạy sau trên GPU, cấu hình huấn luyện cho `train.py`, kiểm thử CPU và hướng dẫn vận hành. Không chạy GPU, không xây evaluator toàn văn hoặc huấn luyện router trong giai đoạn này.

## Quy trình

1. **CPU — khóa dữ liệu.** Chốt phiên bản và checksum nguồn, seed 42. Nhóm liên thông theo ID bài gốc, đoạn hỗ trợ dùng chung và nội dung chuẩn hóa trước khi chia. Giữ riêng toàn bộ validation/test VietDoc và EnDoc, Tiny, Enterprise, các tập đánh giá cũ và LooGLE mọi task/ngôn ngữ, kể cả phần từng xuất hiện trong EnDoc train. Cấm pilot train vào validation; loại nhóm xung đột khỏi dữ liệu mới. Đối chiếu ID gốc, URL và hash trước dịch nếu có; không dựa vào so khớp chữ xuyên ngôn ngữ. Loại toàn bộ nguồn LooGLE khỏi đầu vào train, báo rõ ID chưa ánh xạ. Kiểm tra lại sau khi dựng cửa sổ: context trùng, chuỗi chung 70 từ chuẩn hóa giữa các split, 45 từ với Tiny/Stress. Không sửa tệp dịch đang ghi.
2. **CPU — chuẩn bị.** Lưu JSONL có ID nguồn, nhóm, split, loại truy vấn, context, câu hỏi, đáp án tham chiếu, bằng chứng, độ dài, trạng thái duyệt và lý do loại. Nhóm nhiều câu cùng context trong Parquet `context/prompts/responses`; validation một QA mỗi dòng. Tách hàng đợi context chờ sinh khỏi QA thật. Không ghép tài liệu ngẫu nhiên để tăng độ dài, không cắt mất bằng chứng. Lưu thống kê theo độ dài và số chunk tối thiểu, kiểm tra có cả context ngắn và dài.
3. **GPU sau khi được phép — sinh câu hỏi.** Dùng mô hình sinh câu hỏi hỗ trợ tiếng Việt, đề xuất Gemma-3-12B-IT theo bài báo nếu có quyền truy cập. Lưu prompt và revision. Loại câu lặp, thiếu căn cứ, mơ hồ hoặc đòi kiến thức ngoài tài liệu. Kiểm tra thủ công mẫu phân tầng trước khi mở rộng. Đáp án ở bước sinh câu hỏi chỉ dùng kiểm tra.
4. **GPU — distillation.** Qwen3-4B-Instruct-2507 đọc context và câu hỏi, tự sinh một câu trả lời ở nhiệt độ 0 cho mỗi cặp kể cả QA có sẵn. Giữ riêng đáp án gốc để kiểm tra sai lệch; cách ly câu trả lời sai hoặc không được hỗ trợ. Student nhận câu hỏi và prefix đáp án, context đi qua hypernetwork. Theo `data/self_generate_qa.py`, ghi Parquet dưới `self_gen/` gồm `ctx_ids`, `input_ids`, `response_start_end`, `logprobs_vals`, `logprobs_indices`. Lưu **16 log-xác suất và ID token** mỗi vị trí được chấm, không lưu logits thô vào trường log-xác suất. Kiểm tra offset, EOS, tokenizer, chat template, số vị trí và chỉ số từ vựng qua loader và collator thật. Tách cache theo phiên bản dữ liệu, model và cấu hình; ghi shard nguyên tử, có thể tiếp tục sau gián đoạn.
5. **Kiểm tra cấu hình.** Theo `configs/main_exp/qwen/self_gen_lv1_closed_qa_1_l2l.yaml`: KL, rank 8, `down_proj`, 9 block, 8 latent queries, packing 6.144 token riêng cho context và input, gradient accumulation 11 làm mốc. Giữ giới hạn dự án 1–8 chunk, tối đa 512 token/chunk kể cả định dạng. Packing có thể chứa nhiều context. Dùng trọng số 50% cho 1, 12,5% cho 2, 6,25% mỗi mức 3–8 (làm tròn mức 2 để tổng bằng 100%); chuẩn hóa trên các mức khả thi từng context. Báo phân phối thực tế. Chốt số bước và batch hiệu dụng theo token sau kiểm kê và thử bộ nhớ GPU; không mặc định 8.000 bước từ YAML cũ.

## Nghiệm thu và đánh giá

- CPU: test dữ liệu mẫu cho chia nhóm, rò rỉ, bằng chứng, token và định dạng KL giả lập; đọc lại toàn bộ Parquet, xác nhận checksum và khả năng tái tạo. Báo cáo riêng QA tham chiếu, context chờ sinh, QA đã được teacher duyệt và QA thực sự vào train. Thiếu đầu vào kiểm tra rò rỉ bắt buộc thì chặn phát hành.
- GPU: chạy thử trên mẫu nhỏ trước khi sinh toàn bộ; xác minh KL hữu hạn, gradient hypernetwork, base đóng băng và validation dùng được. Chỉ mở rộng sau kiểm tra mẫu và dự toán chi phí. Không tính dữ liệu giả lập vào sản phẩm.
- Đánh giá ngoài train: giữ nguyên các benchmark hiện tại. LooGLE-VI dùng bản chụp đã hậu kiểm, đủ context và bằng chứng; loại bản chưa xác minh, công bố độ bao phủ. Tách ShortDep và LongDep theo độ dài, số đoạn bằng chứng và loại câu hỏi. So sánh Full Context, RAG, D2L và hybrid trên cùng tài liệu, báo điểm QA, độ trễ và chi phí. Đánh giá toàn tài liệu dài vượt 8 chunk cần quy trình riêng; không dùng đáp án chọn cửa sổ hoặc báo kết quả cắt ngắn như toàn văn. Không dùng test để chỉnh ngưỡng.

Người triển khai chọn kích thước shard, cách lập chỉ mục, lịch retry và mức song song theo tài nguyên. Dữ liệu trung gian ở local; chỉ đưa mã, cấu hình, tài liệu và báo cáo tổng hợp không chứa dữ liệu hạn chế vào Git.
