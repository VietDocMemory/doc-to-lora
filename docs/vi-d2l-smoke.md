# ViD2L v4: kiểm tra trước khi training

> Điểm bắt đầu khi bàn giao hoặc chuyển máy: [vi-d2l-handoff.md](vi-d2l-handoff.md).

## Cập nhật 28/12/2026

**Ưu tiên D2L trước.** Tạm gác LooGLE-VI và Hybrid. `v4_smoke` chỉ dùng ViBidLQA; không phụ thuộc vào việc hoàn thành các bản dịch.

### Gemma 4 BF16

Đã chọn [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) (Apache-2.0) cho pilot/full mới. [Cấu hình](../configs/vi_meta_gemma4.json) khóa model và processor cùng revision. Chưa chạy BF16 trên GPU thuê. Con số 580 QA từ 96 bài ở dưới thuộc bản QAT Q4_0.

**Chuẩn bị trước khi thuê.** Từ gốc repo, dùng môi trường CPU. Dưới `data/raw_datasets/vi_meta/v4_inventory/`:

1. Khôi phục `wiki100/`, `wiki100_v2/`, `wiki100_v3/`, `wiki100_v4/` từ máy cũ. Mỗi thư mục cần `articles.jsonl` (100 dòng có `id`, `url`, `context`) và `audit.json` có `status: "diagnostic_only"`, `sha256` của tệp bài viết. Giữ nguyên byte và bản gốc. Nếu định dạng cũ khác, đối chiếu nguồn và tạo bản chuyển đổi riêng.
2. Chọn 25 bài mới mỗi shard Wikipedia `20231101.vi` theo [danh sách nguồn](../configs/vi_meta_sources.json). Loại bài đã dùng, bài trùng cửa sổ 45/70 từ với dữ liệu bảo lưu và bài chưa rõ quyền sử dụng. Ghi 100 dòng `wiki100_v5/articles.jsonl` với `id`, `url` dạng `https://vi.wikipedia.org/wiki/...`, `title`, `history` (URL lịch sử), `context`, `shard` (chuỗi `00000` đến `00003`), `revision` của snapshot và `license` (`CC BY-SA 3.0`). Người kiểm tra nguồn lập `provenance.jsonl` cho đủ 100 ID theo [hướng dẫn](vi-meta-training.md#định-dạng-phiếu-và-ví-dụ-v3).
3. Sau kiểm toán, lưu `wiki100_v5/audit.json` cùng định dạng, thêm `overlaps` là số bài trùng benchmark đã đo, phải bằng 0. Lệnh dưới kiểm lại mã băm, thông tin nguồn, lịch sử và trùng lặp giữa các bài. Đối chiếu với benchmark phải thực hiện riêng trước khi lập báo cáo.

```bash
export PYTHONPATH=src
python -m scripts.vi_meta.gemma4_trial
```

**Chỉ sau khi duyệt ngân sách:** giới hạn giờ thuê và đặt tự tắt ở nhà cung cấp. Dự kiến một A100 80 GB Linux. Sao chép đúng commit và các đầu vào đã kiểm tra, dùng Python 3.12 trong môi trường riêng với PyTorch CUDA phù hợp driver. Không thay môi trường Qwen.

```bash
set -e
export PYTHONPATH=src
python -m pip install -r requirements-gemma4.txt
python -m scripts.vi_meta.gemma4_trial --execute --hourly "${HOURLY:?}"
```

`HOURLY` là đơn giá được duyệt; lệnh chỉ ước tính chi phí, không áp hạn mức. Sao lưu kết quả về nơi được phép và dừng máy ngay sau lượt chạy, kể cả khi lỗi. Không để máy chờ người duyệt. Báo cáo ghi thời gian từ lúc nạp model qua sinh QA, bộ nhớ tensor cực đại, chi phí ước tính, lỗi, độ phủ và lý do loại. Đối chiếu riêng hóa đơn và VRAM thực tế của máy.

Kết quả ở `wiki100_v5/gemma4_bf16/`: `report.json`, `errors.jsonl`, `candidates.jsonl`, `sample50.jsonl`. Lỗi JSON hoặc phản hồi bị cắt được ghi nhận và bỏ qua trong thử nghiệm; production sẽ dừng. Thiếu 50 bài có QA thì chỉ lưu báo cáo và ứng viên. Không ghi đè thư mục cũ. Người kiểm tra độc lập đọc 50 mẫu từ 50 bài, yêu cầu ≥48/50 và không rò rỉ. Nếu trượt, dừng mở rộng. Dù đạt, vẫn cần kiểm toán và duyệt riêng ở pilot/full. Không dùng dữ liệu thử làm nhãn KL.

Người duyệt lập `wiki100_v5/gemma4_bf16/decisions.jsonl` theo định dạng phiếu production, dùng `id` và `signature` từ `sample50.jsonl`. Khi chạy `generate --mode expand`, giữ nguyên lịch sử, nguồn, thư mục kết quả, các tệp `.receipt` và phiếu này bên cạnh run trong `v4_inventory`. Chương trình kiểm tra cả phiếu thử nghiệm và phiếu production riêng.

### Khử trùng câu hỏi

**Chưa xử lý trên `feat/gemma4-generator` tại `2df5010`.** Trong cùng một bài, `Hội An thuộc tỉnh nào?` và `Hội An thuộc tỉnh nào ?` có thể cùng qua bộ lọc và nhận hai ID. Hàm `normalized` gộp khoảng trắng nhưng vẫn giữ một khoảng trắng trước dấu hỏi ở câu thứ hai.

Việc tiếp theo: chuẩn hóa khoảng trắng trước dấu câu khi so trùng và tạo ID trong `scripts/vi_meta/generate.py`. Giữ nguyên văn câu hỏi để duyệt. Thêm kiểm thử cho hai biến thể trong cùng lượt và giữa hai lượt: chỉ giữ câu đầu, vẫn giữ hai câu hỏi khác ý. Sau khi đổi mã sinh, tạo mẫu và phiếu duyệt mới vì chữ ký cũ sẽ hết hiệu lực.

### Kết quả teacher `bid_v2`

- [x] Thử `bid_v2` trên RTX 3060, 50 QA train từ 45 ngữ cảnh. Lấy theo `digest([42,"bid_v2",id])`, bỏ ID của mẫu gốc và `filter_v1`. Các nhóm tài liệu vẫn thuộc smoke. Qwen3-4B BF16 nhận ngữ cảnh và câu hỏi, không thấy nhãn. Giữ prompt student; chỉ thay chỉ dẫn teacher. Tổng 170,30 giây.

| Chỉ dẫn | Hoàn chỉnh | Khớp chuỗi | Bỏ dấu chấm cuối | Trích liên tiếp và chứa tham chiếu | Vị trí Top-16 |
|---|---:|---:|---:|---:|---:|
| Gốc | 50 | 6 | 10 | 22 | 1.606 |
| Trích điều khoản (`legal`) | 48 | 15 | 17 | 37 | 1.226 |

Đã đối chiếu chữ ký, giải mã, EOS và Top-16 của 98 phản hồi hoàn chỉnh. Dòng 45 của `experiments/bid_v2/review.jsonl` hỏi “tối thiểu bao nhiêu ngày”, trả lời “5 ngày” có căn cứ dù nhãn dài hơn. Dòng 41 cần phân xử vì tiêu chuẩn đánh giá và nội dung thương thảo là hai ý khác nhau. Dòng 35, 36 của `legal` thiếu phản hồi hoàn chỉnh. Không suy ra tỷ lệ đúng từ khớp chuỗi.

- [x] Kiểm tra giới hạn quota. Ba mẫu không trùng ID train: 2/49, 3/50, 6/50 khớp prompt gốc. Nếu dùng lại các phản hồi đã quan sát, tối đa `11 + (628 − 149) = 490` QA train khớp, thiếu ít nhất 10. Đây là giới hạn có điều kiện, chưa chạy mở rộng. Tệp chẩn đoán không phải đầu vào production.
- [ ] Duyệt độc lập mẫu đối chiếu; xác minh từng trường hợp tương đương trước khi giữ. Cần lượt teacher mới có kiểm định riêng, không thay phiếu cũ, không hạ ngưỡng 48/50 hoặc 500 QA train. Chỉ chạy training khi preflight thành công.

### Gemma-4-12B-IT trên cùng 100 bài `wiki100_v4`

- [x] Dùng [bản QAT Q4_0 của Google](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/tree/29d097773436b69ff9feafd636ab4cf873786537), SHA-256 `93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b`. Giữ cấu hình llama.cpp như Gemma 3, tắt suy luận. Cùng 100 văn bản, chỉ dẫn, seed 42, hai lượt tối đa 5 câu và cùng bộ lọc. So sánh các cấu hình cục bộ; Qwen dùng vLLM, template và cửa sổ khác.
- [x] Xác minh chữ ký các tệp, 200 phản hồi dừng bình thường và đọc được JSON; 971 cặp, 946 mục cần bọc chuỗi bằng chứng. Loại 99 không hợp lệ và 2 trùng. Còn 454 + 416 = 870. Chạy lại bộ lọc khớp 580 cặp từ 96 bài. Loại theo lý do đầu tiên: chủ thể 256, định dạng 12, điều kiện số 8, lộ đáp án 7, tương lai 6, nhị phân 1.

| Cấu hình | Giây | JSON lỗi / 200 | QA sau lọc chặt | Bài có QA / 100 |
|---|---:|---:|---:|---:|
| Gemma 4 QAT Q4_0 | 883,41 | 0 | 580 | 96 |
| Qwen3-14B-AWQ | 1.574,55 | 2 | 517 | 87 |
| Gemma 3 Q4_K_M | 1.042,98 | 70 | 78 | 18 |

- [x] Rà soát AI đúng 50 bài đã lấy cho Qwen ở `gemma4_12b_qat/paired50.jsonl` (dòng từ 1; từng model chọn câu riêng). Đủ cả 50 bài. Dòng 4 hỏi thời gian sáng tác, bằng chứng nêu thời gian phổ biến. Dòng 29 hỏi “cánh mấy” nhưng trả lời hướng. Dòng 32 lộ tên ca khúc trong câu hỏi, dấu ngoặc kép khiến bộ lọc bỏ sót. Dòng 33 hỏi cả năm và chiều dài nhưng chỉ trả chiều dài. Tối đa 46/50 theo tiêu chí chặt, chưa đạt 48/50. `sample50.jsonl` chọn độc lập, chỉ chung 34 ID với mẫu ghép.

Ưu tiên Gemma 4 cho thử nghiệm tiếp theo về sản lượng. Chưa xác nhận chất lượng ngữ nghĩa cao hơn Qwen, chưa duyệt thủ công, chưa sinh target KL từ các câu này. Dữ liệu ở `data/raw_datasets/vi_meta/v4_inventory/wiki100_v4/gemma4_12b_qat/`.

### Gemma-3-12B-IT trên cùng 100 bài `wiki100_v4`

- [x] Chạy [Unsloth GGUF Q4_K_M](https://huggingface.co/unsloth/gemma-3-12b-it-GGUF/tree/d15e4c7dc21dc55d56bf8549db57a71ad8a2a35d) trên RTX 3060, llama.cpp `88405c1af`, 3 luồng yêu cầu, 4.096 token mỗi luồng. SHA-256 trọng số `15b8fd9d8672cd4240c178c217ca781409291f34e353d2e913b29c7602ceb3ff`. Giữ chỉ dẫn tiếng Việt của Qwen, 5 + 5, nhiệt độ 0, seed 42, tối đa 1.024 token đầu ra. Khác lượng tử hóa, template chat, bộ máy suy luận và cửa sổ context. Đây là so sánh hai cấu hình cục bộ.
- [x] Đối chiếu 200 phản hồi Gemma, chữ ký và thứ tự 50 bài Qwen. Cả 200 dừng bình thường, 70 lỗi JSON (36 + 34). Có 615 cặp đọc được, 103 bị loại ban đầu. Trong 512 cặp còn lại, loại tiếp 237 vì định dạng, 177 vì chủ thể, 18 vì lộ đáp án, 1 nhị phân và 1 nói về tương lai.

| Chỉ số | Qwen3-14B-AWQ | Gemma-3-12B-IT Q4_K_M |
|---|---:|---:|
| Giây | 1.574,55 | 1.042,98 |
| Lỗi JSON / 200 | 2 | 70 |
| Qua kiểm tra ban đầu | 836 | 512 |
| Qua lọc chặt / bài có QA | 517 / 87 | 78 / 18 |
| Bài có QA trong 50 bài đối chiếu | 50 | 11 |
| Sau chuẩn hóa dấu câu: QA / bài có QA | 517 / 87 | 306 / 64 |
| Sau chuẩn hóa: bài có QA trong 50 bài đối chiếu | 50 | 35 |

- [x] Thử hậu xử lý riêng: thay `?,` và `?;` cuối câu bằng `?`, tính lại ID, loại trùng và chạy lại bộ lọc. Đổi 367 câu Gemma, 0 câu Qwen. Không sửa JSON lỗi, đáp án hay bằng chứng; không sinh lại lượt hai. Mẫu ghép chọn theo bài Qwen nên độ phủ trên 100 bài là cơ sở so sánh chính.
- [x] Rà soát AI 50 bài khác nhau có QA sau chuẩn hóa (`gemma12_q4/punctuation_only/sample.jsonl`, đánh số từ 1). Dòng 1 gán 10 m sạt lở cho hiện tượng bồi lấp; dòng 10 hỏi thí nghiệm nhưng trả lời giả thuyết; dòng 30 hỏi nhiều tên gọi nhưng chỉ trả một. Tối đa 47/50 theo tiêu chí chặt. Mẫu này khác mẫu ghép. Chưa duyệt thủ công.

Giữ Qwen3-14B-AWQ cho thử nghiệm tiếp theo theo số QA và độ phủ. Chưa đo tác động đến teacher hay training. Tệp tại `data/raw_datasets/vi_meta/v4_inventory/wiki100_v4/gemma12_q4/`; không đưa vào train.

### Thí nghiệm bổ sung và benchmark tạm gác

- [x] Đối chiếu `../translate-dataset/loogle-vi/audit-short/round2/shortdep_qa.jsonl` (1.951) và `audit-long/longdep_qa.jsonl` (1.101) với revision `4b50b4c` theo task, ID, doc_id. Không thiếu hoặc trùng ID. Tệp LongDep ở thư mục cha chỉ có 331 dòng.
- [x] Theo mã băm nội dung gốc, ShortDep và LongDep chung 60 tài liệu, tổng 185 tài liệu riêng biệt. Hai bản dịch của `Néron (Isère)` khác nhau. Giữ cùng nhóm bảo lưu cho cả hai bản. Không dùng LooGLE để train.
- [ ] Hậu kiểm `audit-short/round2/candidates.jsonl` (SHA-256 `18ab00aeb5983bad3bccdd866d796da4a8f19cdedc3ad7f7d4db6fe91c5d20e4`): 1.896 ứng viên, 55 loại. Tách 204 câu đổi nhãn; 1.432/1.896 dẫn chứng không khớp nguyên văn, cần kiểm tra căn cứ theo đoạn. LongDep còn 500 dòng gắn cờ. Chưa khóa benchmark.
- [ ] Kiểm kê đủ đầu vào: Cloze 602/2.880, Summarization 0/516; 13 JSONL phân tầng chưa có ở đường dẫn đã cấu hình. Không dùng sự tồn tại của 4 tệp làm tiêu chí hoàn tất.
- [x] `wiki100_v4`: tái dựng 200 yêu cầu và 836 QA, giữ 517 từ 87 bài, xuất `awq14/screen/review.jsonl` cho 50 bài. Prompt dài nhất 1.729 token, vượt mức 1.536 để dành đủ 1.024 token sinh trong cửa sổ 2.560. Hai phản hồi lỗi JSON, chưa xác định nguyên nhân. Chưa duyệt nội dung hoặc sinh KL. Preflight smoke 1 bước vẫn thiếu `teacher_report`.
- [x] Rà soát AI mẫu Wikipedia: dòng 9 hỏi tên nhưng chỉ có vai trò, dòng 38 nhầm đường ở điểm đầu và điểm cuối, dòng 43 suy ra nơi phát hiện từ danh mục phân bố. Tối đa 47/50 theo tiêu chí chặt. Không chuyển sang train.

## Trạng thái CPU ngày 24/12/2026

Nhánh `vn`, commit nền `57252c2`. Các SHA đầy đủ nằm trong [cấu hình v4](../configs/vi_meta_v4.json). Đã chạy teacher thật trên máy cá nhân, chưa cập nhật trọng số hoặc thuê GPU.

- [x] Đối chiếu VietDoc `b927695`, bao gồm 9 Parquet cũ; kiểm tra `trainer_state.json` pilot để đối chiếu lịch sử.
- [x] Tải `args.yaml` và checkpoint Qwen `checkpoint-20000` của SakanaAI `7514da3`; SHA-256 trọng số khớp `6438b46c828dd3b5f88f21add0f7f5cacc7994d47bf15eda266786a506044591`.
- [x] Kiểm kê 28 tệp đầu vào theo cấu hình gốc và ánh xạ 772 tài liệu LooGLE gốc. Giữ bản dịch đang chạy ngoài lượt thử.
- [x] Dựng Raw smoke từ `vietdoc_meta_reference`, loại VIMQA, giữ QA ViBidLQA có bằng chứng và tối đa 8 câu mỗi ngữ cảnh train.
- [x] Đối chiếu 6.778 hàng test của bảy bộ phân tầng theo nội dung chuẩn hóa và cửa sổ 70/45 từ. Áp dụng thêm kiểm tra 45 từ cho cả Small/Medium; loại 63 QA thuộc 4 nhóm từ tập ứng viên validation trước khi lấy mẫu.
- [x] Dựng hai lần; SHA-256 của cả 6 tệp dữ liệu trùng nhau. Bản sao `data/raw_datasets/vi_meta/v4_smoke.zip` chứa thư mục `v4_smoke/` cùng manifest và báo cáo. Giải nén vào `data/raw_datasets/vi_meta/` trên máy GPU, không đưa ZIP vào Git.
- [x] Kiểm tra đọc lại Parquet, packing, collator, KL và lan truyền ngược trên CPU với phân phối kiểm thử.
- [x] Giải nén ZIP vào thư mục tạm, dùng tokenizer Qwen và loader thật với đáp án tham chiếu cùng Top-16 mô phỏng. Giữ đủ 628 QA train và 32 QA validation; 13.921 nhãn khớp 13.921 vị trí phân phối, chunk dài nhất 473 token. Không lưu các target mô phỏng vào dữ liệu huấn luyện.
- [x] Chạy Qwen3-4B lấy 50 mẫu teacher trên RTX 3060, WSL2 Ubuntu 24.04, vLLM 0.8.5.post1.
- [x] Đọc lại 47 bộ tensor thật trong thư mục tạm, kiểm tra loader và phép tính loss với logits đồng đều. Không lưu bộ Parquet này để train.
- [ ] Duyệt thủ công. Dừng mở rộng: chỉ 47/50 câu hoàn chỉnh, dưới mức 48/50 ngay cả khi mọi câu hoàn chỉnh đều đúng.
- [ ] Sinh Top-16 thật, xác nhận preflight, chạy 1 bước rồi tối đa 20 bước.
- [ ] Khôi phục 13 JSONL gốc và khóa bản sao bốn JSONL dịch khi sẵn sàng, trước khi chạy pilot/full.

| Phần smoke | QA tham chiếu | Ngữ cảnh | Nhóm |
|---|---:|---:|---:|
| Train | 628 | 100 | 7 |
| Validation | 32 | 32 | 20 |

Không có nhóm chung giữa hai split. Cả 100 ngữ cảnh train đều vừa một chunk. Đây là phép kiểm tra kỹ thuật có thiên lệch về ngữ cảnh nhiều câu hỏi; không dùng để báo điểm, chọn router hay kết luận về tài liệu dài. Parquet test thiếu ID nhóm gốc, nên kiểm tra nội dung chưa đủ thay cho kiểm toán toàn bộ tài liệu.

### Kết quả teacher lần đầu

Thời gian 130,46 giây gồm tải model. Đã kiểm tra chữ ký và 1.704 vị trí Top-16 của 47 câu hoàn chỉnh. Sau chuẩn hóa: 2 khớp chính xác, 21 chứa đáp án kèm nội dung khác, 1 nằm trong đáp án dài hơn và 23 khác. Ba câu không có target hoàn chỉnh. Chưa đánh giá đúng sai ngữ nghĩa. Không tự tạo phiếu duyệt. Giữ bản gốc trước khi thử prompt trích nguyên văn ở lượt riêng.

Để tái lập trên máy này, chạy trong WSL với tài khoản `vid2l` tại thư mục dự án, đặt `VLLM_USE_V1=0`, `HF_HUB_OFFLINE=1`, `HF_HUB_CACHE=/mnt/c/Users/Admin/.cache/huggingface/hub`, `PYTHONPATH=src` và dùng `/home/vid2l/vllm/bin/python`. Riêng `v4_smoke` dùng 84% VRAM, 1 yêu cầu, tối đa 1.024 token và `enforce_eager=True`. Gói TAR trước đó chưa có thay đổi này.

### Kiểm tra kỹ thuật bằng tensor thật

Đối chiếu chữ ký `teacher/batch.json`, checksum, ID, context, prompt student và đáp án giải mã với `master.jsonl` và `teacher/sample.jsonl`. Với 47 phản hồi có EOS, ghi tạm mỗi QA một dòng Parquet, ép `float16` và `int32`, đọc lại bằng loader và collator thật. Chạy tuần tự trên CPU Windows. Cả 46 QA thuộc split train còn đủ 1.697 vị trí nhãn sau packing, còn một QA validation với 7 vị trí; chunk dài nhất 368 token. Đã xóa thư mục tạm. Việc kiểm tra bao gồm cả câu sai nội dung để kiểm tra định dạng.

Trên câu train có chuỗi input ngắn nhất (8 token trả lời gồm EOS), `DistillationTrainer.compute_loss` với logits bằng 0 và L1 bằng 0 cho 11,92973137. Đối chiếu trực tiếp `log(kích thước từ vựng) × trung bình tổng xác suất Top-16` cho 11,92973169. Gradient theo logits hữu hạn, chuẩn L2 0,34229. Chưa chạy forward/backward của hypernetwork, chưa đo loss của checkpoint.

**Điều kiện dừng smoke:** mẫu đã khóa chỉ có 47/50 phản hồi hoàn chỉnh, không thể đạt 48/50 dù duyệt tất cả phản hồi hoàn chỉnh. Chỉ 2 câu train khớp chuỗi; câu validation “Giai đoạn hai.” khác “giai đoạn hai” do dấu chấm. Nếu chỉ bỏ dấu chấm cuối ở hai phía thì 9 câu train và 1 câu validation khớp. Không áp dụng thay đổi này. Việc duyệt một mẫu Wikipedia riêng không thay thế yêu cầu về mẫu ViBidLQA của `v4_smoke`.

### So sánh prompt teacher trên cùng 50 câu

- [x] Giữ nguyên 49 câu train, 1 câu validation, thứ tự, prompt student, seed 42, giới hạn 128 token và Top-16. Chỉ thay chỉ dẫn teacher. Kiểm tra lại mã băm, EOS và tensor của mọi câu hoàn chỉnh.

| Prompt | Hoàn chỉnh | Khớp chuẩn hóa | Chứa đáp án chuẩn hóa | Trích nguyên văn | F1 theo từ |
|---|---:|---:|---:|---:|---:|
| Gốc | 47 | 2 | 23 | 7 | 53,67% |
| `extract_v1` | 44 | 0 | 38 | 37 | 47,74% |
| `phrase_v1` | 50 | 7 | 8 | 32 | 49,80% |

F1 là trung bình trên 50 câu, tính giao đa tập sau chuẩn hóa NFC, chữ thường và tách khoảng trắng, giữ dấu câu. Câu không hoàn chỉnh tính 0. Trích nguyên văn yêu cầu chuỗi xuất hiện chính xác trong ngữ cảnh. Đây là mẫu chẩn đoán có cả train và validation, không dùng làm điểm benchmark.

`extract_v1` thường chép cả câu; `phrase_v1` có thể bỏ điều kiện quan trọng. Chưa thay prompt mặc định hoặc duyệt mở rộng. Tệp cục bộ `data/raw_datasets/vi_meta/v4_smoke/experiments/comparison.jsonl` lưu từng câu và ba đáp án; từng thư mục thử nghiệm lưu `settings.json`, `targets.jsonl`, `answers.jsonl` và `summary.json`. Không dùng các tensor thử nghiệm làm đầu vào training.

### Kiểm tra theo bằng chứng và thử bộ lọc (24/12/2026)

[Doc-to-LoRA](https://arxiv.org/html/2602.15902) mô tả việc bỏ đáp án do mô hình sinh câu hỏi tạo ra, sau đó lấy một phản hồi của teacher theo từng cặp ngữ cảnh–câu hỏi và lưu Top-16. [Mã tạo dữ liệu](../data/self_generate_qa.py#L373-L438) bỏ lượt không dừng bình thường, tách ngữ cảnh khỏi input student và lưu phân phối. Đoạn này không đòi Exact Match với nhãn có sẵn. Paper cũng ghi nhận Qwen3-4B trả lời dài; cách báo ROUGE-L recall khi đánh giá không phải quy tắc duyệt dữ liệu train.

**Rà soát của trợ lý AI, chưa phải phiếu duyệt của người kiểm tra.** Đánh số từ 1 trong `teacher/sample.jsonl`. Xét câu trả lời có đáp ứng câu hỏi và có căn cứ trong đoạn được cung cấp hay không; không xác nhận tính đúng đắn của văn bản pháp luật ngoài đoạn đó.

| Phân loại sơ bộ | Dòng | Nhận xét |
|---|---|---|
| Có căn cứ, khớp chính xác | 16, 35 | Nêu đúng số điều. |
| Có căn cứ, khác chuỗi | 1–9, 11–13, 15, 17, 19–21, 23–24, 26, 30, 32–34, 37–42, 44, 46–47, 49 | Chấp nhận diễn đạt tương đương hoặc thêm thông tin có trong đoạn. Ví dụ dòng 8: “5 tỷ” và “dưới 05 tỷ” khi câu hỏi đã có từ “dưới”. |
| Cần phân xử về phạm vi | 28, 31, 36, 50 | Lần lượt: loại đơn giá; điều kiện đổi nhà thầu; từ “chỉ” khi còn trường hợp Điều 78; nội dung một khoản so với toàn điều. |
| Sai hoặc thiếu ý trọng yếu | 10, 14, 27, 29, 43, 45, 48 | 10 đổi “có thể” thành “chỉ”; 14 nhầm phạm vi điều với khoản; 27 thêm điều kiện ngoài đoạn; 29 và 43 trả lời số khoản/điều thay vì tên nội dung/quy trình; 45 tự thêm số hiệu nghị định; 48 thiếu “có hiệu lực”. |
| Không hoàn chỉnh | 18, 22, 25 | Không có target hợp lệ. |

**Thử nghiệm `filter_v1`**: lấy train theo thứ tự tăng của `digest([42, "filter_v1", id])`, loại mọi câu hỏi và ngữ cảnh trùng sau chuẩn hóa với lượt cũ hoặc đã chọn. Dừng ở 50 câu. Không trùng ID, câu hỏi hoặc ngữ cảnh, nhưng vẫn chung cả 7 nhóm tài liệu train. Giữ prompt gốc. Điều kiện sàng lọc được ghi trước khi sinh: target hoàn chỉnh, câu trả lời chuẩn hóa bỏ dấu chấm cuối nằm liên tiếp trong ngữ cảnh và chứa đáp án chuẩn hóa. Kiểm tra thêm ranh giới từ/số sau thử nghiệm không thay đổi số lượng. Đây là danh sách để đọc lại, không tự động duyệt.

| Mẫu | Target hợp lệ | Exact Match | Ứng viên theo đoạn | Vị trí Top-16 |
|---|---:|---:|---:|---:|
| Gốc (49 train, 1 validation) | 47/50 | 2/50 | 17/50 | 1.704 |
| Mới (50 train) | 50/50 | 3/50 | 20/50 | 1.637 |

Mẫu mới: dòng 21 ghép tiêu đề với “khoản 5”, dòng 50 dùng tên văn bản như trong dữ liệu nhưng câu hỏi lẫn luật với nghị định. Cần rà soát cả các câu bị loại: dòng 9 chỉ nêu tên hai bộ theo đúng câu hỏi, trong khi đáp án tham chiếu dài hơn. Không suy ra độ chính xác từ tỷ lệ được chọn. Để có 500 QA từ 628 câu train cần giữ ít nhất 79,6%; cả hai phép lọc đều chưa cho thấy đủ độ phủ. Giữ nguyên chặn mở rộng và duyệt tay ≥95%.

Tệp cục bộ dưới `data/raw_datasets/vi_meta/v4_smoke/experiments/filter_v1/`: `settings.json` (ID, cấu hình và tiêu chí), `answers.jsonl`, `targets.jsonl`, `baseline_screen.jsonl`, `fresh_screen.jsonl`. Hai tệp cuối có chỉ số dòng, ID và kết quả từng bộ lọc. Không đưa dữ liệu chẩn đoán vào trainer.

### Wikipedia VI: thử sinh câu hỏi hai lượt trên 100 bài

- [x] Kiểm tra checksum 4 shard `20231101.vi`, [thẻ dữ liệu và giấy phép CC BY-SA 3.0](https://huggingface.co/datasets/wikimedia/wikipedia/blob/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/README.md). Giữ URL, liên kết lịch sử, ID, revision và nội dung cục bộ. Chưa duyệt từng bài để phát hành.
- [x] Mỗi shard lấy 50 bài đầu đủ điều kiện rồi chọn 25 theo thứ tự `digest([42,id])`. Bài dài 257–512 token, 900–2.400 ký tự, ít nhất 150 từ tách bằng khoảng trắng và 5 dấu chấm, URL Wikipedia VI, loại nội dung có `http` hoặc từ `prompt`, `instruction`, `chatgpt`. Không ứng viên nào trong 200 bài trùng cửa sổ 70/45 từ với 35.371 dòng đã kiểm tra. Còn thiếu dữ liệu kiểm toán; tập này chỉ để chẩn đoán. Mẫu thiên về một số chủ đề như thực vật và địa danh, không đại diện cho Wikipedia.
- [x] Chạy Qwen3-4B-Instruct-2507 BF16 trên RTX 3060, 343,75 giây gồm tải model. Đây là thử nghiệm với model nhỏ hơn Qwen3-14B đã lên kế hoạch. Hai lượt, tối đa 5 câu/lượt, lượt sau thấy các QA qua lọc của lượt đầu. Nhiệt độ 0, seed 42, mỗi phản hồi tối đa 1.024 token. Chưa chạy teacher KL trên Wikipedia.

| Lượt | Phản hồi JSON lỗi | Cặp đọc được | Sai định dạng hoặc bằng chứng | Trùng câu hỏi trong bài | Giữ lại |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 500 | 76 | 0 | 424 |
| 2 | 3 | 439 | 72 | 26 | 341 |
| Tổng | 3 | 939 | 148 | 26 | 765 |

100 bài có từ 3 đến 10 cặp, 26 bài đủ 10. Cả 765 câu khác nhau sau chuẩn hóa chuỗi. Kiểm tra `grounded(..., "single")` chỉ xác nhận hình thức và sự xuất hiện của chuỗi. Chưa loại hết câu đồng nghĩa, câu mơ hồ hoặc câu hỏi không được đoạn trích trả lời.

**Rà soát sơ bộ của trợ lý AI**: chọn theo `digest([42,id])`, mỗi bài tối đa một câu, dừng tại 50 bài. Số dòng từ 1 trong `sample50.jsonl`. Ít nhất 4 lỗi rõ ràng:

| Dòng | Vấn đề |
|---|---|
| 24 | Hỏi tên loài; đáp án chỉ ghi “Loài này” và thông tin mô tả. |
| 25 | Hỏi cả vương quốc và thời kỳ của Copán, trích dẫn không nêu thời kỳ. |
| 32 | Hỏi nguyên nhân, bằng chứng chỉ xác nhận thông báo về chất đặc fermion. |
| 38 | Hỏi thành phố, đáp án là Vịnh Fundy. |

Các dòng 11 và 33 dùng đại từ thiếu đối tượng rõ ràng; 30 và 37 có nhiều đáp án hoặc liệt kê thiếu; 31 cần phân biệt thông báo dự kiến hợp nhất với thời điểm hợp nhất thực tế. Kể cả chỉ loại bốn lỗi rõ ràng, tối đa 46/50 đạt, dưới 48/50. Không tạo phiếu duyệt. Lượt tiếp theo nên thử câu hỏi tự nêu đối tượng, chỉ hỏi một dữ kiện, loại câu hỏi nguyên nhân thiếu căn cứ và kiểm tra loại thực thể. Đánh giá lại trên các bài chưa dùng để sửa prompt.

Tệp trong `data/raw_datasets/vi_meta/v4_inventory/wiki100/`: `articles.jsonl`, `audit.json`, `generation.json`, `raw_1.jsonl`, `raw_2.jsonl`, `qa.jsonl`, `report.json` và `sample50.jsonl`. Đáp án sinh cùng câu hỏi chỉ phục vụ kiểm tra, không dùng trực tiếp làm nhãn KL.

### Wikipedia VI: prompt sửa đổi trên 100 bài mới

- [x] Lấy các ứng viên đủ điều kiện thứ 51–100 trong mỗi shard, giữ cùng cách xếp thứ tự theo seed 42. Đối chiếu 35.371 dòng cũ và 100 bài thử lần đầu, loại 4/200 ứng viên trùng cửa sổ. Chọn 25 bài mỗi shard, dài 258–498 token. Không trùng ID, URL hoặc nội dung chuẩn hóa với 100 bài trước.
- [x] Giữ Qwen3-4B BF16 và tham số sinh cũ. Yêu cầu một dữ kiện, nêu rõ đối tượng, đúng loại đáp án, tránh suy luận và cho phép trả ít câu hơn. Đổi cả tập bài lẫn prompt nên không thể quy chênh lệch giữa hai lần cho riêng prompt.
- [x] Khôi phục định dạng và chạy lại lượt hai. Trong lượt đầu, 494/498 mục có `evidence` dạng chuỗi; bộ lọc gốc đòi danh sách. Lượt hai ban đầu nhận danh sách rỗng nên lặp nguyên kết quả lượt một. Giữ các tệp gốc để tra cứu. Chỉ trong thử nghiệm, bọc chuỗi thành danh sách một phần tử, không sửa nội dung, chạy lại `grounded` rồi sinh lại lượt hai với các câu đã qua lọc. Không cộng lượt bị lặp vào số liệu.

| Lượt | Cặp đọc được | Bọc chuỗi | Sai định dạng hoặc bằng chứng | Trùng trong bài | Giữ lại |
|---|---:|---:|---:|---:|---:|
| 1 | 498 | 494 | 82 | 0 | 416 |
| 2 chạy lại | 406 | 5 | 166 | 19 | 221 |
| Tổng | 904 | 499 | 248 | 19 | 637 |

Một phản hồi lượt hai không đọc được JSON. Tái dựng từ phản hồi gốc khớp đủ 637 câu, đáp án và trích dẫn. Cả 100 bài đều có QA, trung bình 6,37 cặp/bài. Có 38 chuỗi đáp án xuất hiện trong câu hỏi sau chuẩn hóa; đây chỉ là dấu hiệu cần xem lại vì cả số và chuỗi ngắn có thể trùng tình cờ.

**Kiểm tra của trợ lý AI**, cùng quy tắc chọn 50 bài như lần đầu. Ít nhất 7 mẫu không đáp ứng tiêu chí, tối đa 43/50 (86%) có thể đạt. Chưa có phê duyệt thủ công.

| Dòng trong `recovered/sample50.jsonl` | Lỗi |
|---|---|
| 1, 49 | Câu hỏi chứa sẵn đáp án “Tọa Tri Vương” hoặc “hút mật ngực đỏ”. |
| 2, 39 | Không nêu tên quả bóng hoặc nhóm trộm, thiếu đối tượng để hiểu câu hỏi độc lập. |
| 11 | Coi 3,5 m là chiều cao tối đa dù đoạn trích ghi “3,5m hay hơn”. |
| 18 | Ngày tháng trong nguồn bị lỗi: “6 sáu 4”. |
| 30 | Hỏi đặc trưng khác biệt của ấu trùng, trích dẫn chỉ nói chúng khác nhau. |

Tệp nằm tại `data/raw_datasets/vi_meta/v4_inventory/wiki100_v2/`. Dùng `recovered/report.json`, `recovered/generation.json`, `recovered/qa.jsonl` và `recovered/sample50.jsonl` cho kết quả sau khôi phục. `report.json` ở thư mục cha ghi lần lỗi định dạng. Không chuyển sang sinh KL hoặc train. Đề xuất thử lọc trước khi lấy mẫu trên tập mới: phát hiện đáp án lộ trong câu hỏi theo ranh giới từ, xác định chủ thể, đối chiếu đơn vị và các từ chỉ giới hạn. Chưa áp dụng các luật này cho pipeline chính.

### So sánh Qwen3-14B-AWQ và Qwen3-4B trên Wikipedia

- [x] Tải [Qwen3-14B-AWQ](https://huggingface.co/Qwen/Qwen3-14B-AWQ/tree/31c69efc29464b6bb0aee1398b5a7b50a99340c3) (Apache-2.0) vào cache WSL2; SHA-256 hai shard khớp metadata. Chạy trên RTX 3060 với vLLM 0.8.5.post1, `dtype=half`, `enable_thinking=False`, `max_model_len=2560`, tối đa 5 yêu cầu song song, ngân sách VRAM 87%. Có cảnh báo tính lại do thiếu KV cache.
- [x] Dùng cùng 100 bài và chỉ dẫn từ `wiki100_v2/recovered/generation.json`, seed 42, nhiệt độ 0, 1.024 token đầu ra mỗi lượt. Áp dụng cùng quy tắc bọc chuỗi trích dẫn, kiểm tra bằng chứng và loại trùng. Model 14B dùng template chat riêng. So sánh hai cấu hình triển khai, không tách riêng ảnh hưởng của số tham số và lượng tử hóa.
- [x] Đối chiếu đúng 50 bài đã chọn cho 4B. Chọn câu theo `digest([42,id])` nhỏ nhất trong mỗi bài cho từng model. Cả 50 bài đều có câu ở cả hai lượt thử; các câu hỏi có thể khác nhau.

| Chỉ số trên 100 bài | 4B BF16 | 14B AWQ |
|---|---:|---:|
| QA qua lọc lượt 1 / lượt 2 | 416 / 221 | 438 / 388 |
| Tổng qua lọc | 637 | 826 |
| Bài có ít nhất một QA | 100 | 98 |
| Đáp án có mặt trong câu hỏi theo ranh giới từ/số | 37 (5,81%) | 50 (6,05%) |

14B chạy trong 1.516,93 giây. Từ 969 cặp đọc được, bộ lọc loại 135 cặp sai định dạng hoặc bằng chứng và 8 câu trùng; 5 phản hồi JSON lỗi không tính vào 969. Hai bài không có QA là Cholecalciferol và Quizás, quizás, quizás. Kiểm tra lại toàn bộ 826 cặp bằng `grounded` và đối chiếu checksum. Kết quả nằm ở `data/raw_datasets/vi_meta/v4_inventory/wiki100_v2/awq14/`.

Rà soát sơ bộ bằng AI trên `awq14/sample50.jsonl` (đánh số từ 1): dòng 1 hỏi tên nhưng đáp “người thiếp”; 2 không xác định quả bóng nào; 30 không nêu đặc điểm khác biệt của ấu trùng; 33 lộ đáp án “hồ Bodensee”; 37 là câu có/không, ngoài tiêu chí; 45 hỏi về xã nhưng bằng chứng ghi phường, cần loại vì nguồn không nhất quán. Tối đa 44/50 (88%) có thể đạt. Đây là mức trần, chưa có phiếu duyệt độc lập. Không kết luận 14B chính xác hơn dựa vào số QA. Dừng trước khi sinh target KL. Ưu tiên lọc thêm câu lộ đáp án, câu có/không và câu thiếu chủ thể rồi đánh giá trên bài mới.

### Bộ lọc sau sinh: 100 bài Wikipedia mới (`wiki100_v3`)

- [x] Khóa `scripts/vi_meta/wiki_screen.py` trước khi sinh. Lấy ứng viên 101–150 mỗi shard, đối chiếu 35.371 dòng có nội dung và 200 bài cũ, chọn 25 bài/shard. Không phát hiện trùng cửa sổ trong 200 ứng viên; 100 bài chọn dài 258–510 token. Vẫn thiếu dữ liệu kiểm toán đầy đủ.
- [x] Qwen3-14B-AWQ sinh hai lượt trong 1.529 giây. Có 975 cặp đọc được, 3 phản hồi JSON lỗi; loại 111 cặp sai bằng chứng/định dạng và 27 trùng. Còn 837 cặp từ 99 bài.
- [x] Chạy `uv run --no-sync python -m scripts.vi_meta.wiki_sample` với `PYTHONPATH=src`. Đối chiếu 20 lô phản hồi, chữ ký tệp và 837 ID. Còn **417/837 cặp (49,8%) từ 76 bài**. Lý do loại đầu tiên: thiếu cụm tiêu đề trong câu hỏi 355, lộ đáp án 40, định dạng 18, ranh giới đáp án 3, câu hỏi nhị phân 3, sai giới hạn 1. Tiêu đề là tiêu chí đại diện, có thể loại nhầm câu dùng tên khác. Trên 826 cặp cũ, cùng bộ lọc giữ 493.
- [x] Rà soát AI 50 mẫu sau lọc, lấy theo thứ tự `digest([42,id])`, tối đa một câu/bài. Chưa có phê duyệt của người kiểm tra. 14 câu có “Acer” trong câu hỏi, nên không suy rộng kết quả sang toàn Wikipedia.

| Dòng trong `awq14/screen/sample50.jsonl` | Lý do tạm giữ lại để kiểm tra, chưa chấp nhận |
|---|---|
| 7 | Nguồn “sẽ bán ra vào tháng 2014” thiếu tháng và chỉ nêu kế hoạch; câu hỏi hỏi việc đã bán ra. |
| 22 | Ký hiệu “Günther 1877:39” không trực tiếp xác nhận năm công nhận phân loài. |
| 34 | Bằng chứng ghi “hơn 896.000 mục từ”, đáp án bỏ mất “hơn”. |

Theo tiêu chí chặt trên, tối đa 47/50 có thể duyệt, dưới ngưỡng 48/50. Ngoài ra, dòng 27 có dấu hiệu mất định dạng số mũ, dòng 28 chỉ dẫn nhãn phân loại ở cuối bài. Chưa đo độ chính xác trước và sau lọc trên cùng mẫu. Không tự động tạo phiếu duyệt hoặc đưa các cặp này vào huấn luyện.

Kết quả cục bộ: `data/raw_datasets/vi_meta/v4_inventory/wiki100_v3/awq14/screen/` gồm `report.json`, `candidates.jsonl`, `excluded.jsonl` và `sample50.jsonl`. Bước kế tiếp: kiểm tra các từ chỉ giới hạn và thời điểm, loại bằng chứng chỉ lấy từ danh mục cuối bài, lấy mẫu đa dạng chủ đề và kiểm tra các câu bị loại do tên gọi thay thế.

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
3. Sinh mẫu bằng lệnh dưới; smoke sử dụng câu hỏi gốc, bỏ qua bước sinh câu hỏi. Teacher Qwen3-4B sinh tối đa 128 token, nhiệt độ 0, Top-16.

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

Sau khi khôi phục benchmark, dùng `scripts.vi_meta.inventory --offline --run v4_inventory --translation <thư_mục_bản_sao_đã_khóa>` qua `uv run --no-sync python -m`. Cần cache shard FineWeb2 đã khóa trong `scripts/vi_meta/v4.py`. `python -m scripts.vi_meta.v4 --level preview` chỉ đếm; `--level pilot` hoặc `--level full` yêu cầu manifest đã kiểm định. Các run tương ứng là `v4_pilot`, `v4_full`. Duyệt xuất xứ từng bài trước bước `generate`; tiếp tục [duyệt mẫu Gemma 4 BF16](vi-meta-training.md#vid2l-v4-pilotfull), sau đó chạy teacher và preflight theo tên run. Không xuất bản dữ liệu thử.
