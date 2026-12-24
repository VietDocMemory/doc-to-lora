# ViD2L-Meta v4 và ViHybrid: phương án nghiên cứu và checklist

**Đề tài:** Xây dựng mô hình bộ nhớ hybrid thích nghi theo truy vấn cho hỏi đáp ngữ cảnh rộng trên tài liệu dài tiếng Việt.

**Ngày:** 24/12/2026 · **Phạm vi:** single-hop và wide-context QA · **Trạng thái:** Đã chạy 50 mẫu teacher thật, 47 hoàn chỉnh, 2 khớp chính xác. Tạm dừng trước mở rộng và huấn luyện.

**Quyết định chính:** Tiếp tục huấn luyện hypernetwork Doc-to-LoRA từ checkpoint Qwen của SakanaAI để tạo **ViD2L**. Sau đó xây dựng **ViHybrid**, hệ thống chọn giữa LoRA, truy xuất văn bản và kết hợp cả hai cho từng câu hỏi.

**Ưu tiên hiện tại:** [Chạy thử D2L bằng QA có sẵn](vi-d2l-smoke.md). LooGLE-VI đang dịch; tạm hoãn khóa bản dịch. Pilot/full vẫn cần 13 JSONL và kiểm tra đủ đầu vào.

## 1. Câu hỏi nghiên cứu và tiêu chí lựa chọn

1. Continued meta-training trên dữ liệu tiếng Việt cải thiện Token F1 bao nhiêu so với checkpoint SakanaAI? Chất lượng tiếng Anh có giảm trên EnDoc không?
2. Với tài liệu dài, chọn LoRA theo truy vấn có giảm suy giảm chất lượng khi ghép nhiều adapter không?
3. Ở cùng ngân sách token hoặc độ trễ, định tuyến thích nghi có cải thiện F1 so với RAG có reranker và hybrid cố định không?

Chọn cấu hình bằng **Token F1 trên validation**, so sánh trong cùng ngân sách tài nguyên. Nếu chất lượng tương đương, ưu tiên độ trễ P95 và chi phí thấp hơn. Báo cáo cả trường hợp phương án đề xuất thua baseline. Khóa cấu hình, ngưỡng và quy tắc chấm trước khi đánh giá test.

## 2. Kiến trúc và mô hình

```text
Tài liệu → chuẩn hóa → chia đoạn có ID và vị trí trong tài liệu
                         ├─ ViD2L → LoRA theo đoạn
                         └─ Qwen Embedding → chỉ mục và văn bản gốc

Câu hỏi → truy xuất 20 đoạn → rerank → router chọn chế độ
                                        ├─ ViD2L: LoRA đã chọn
                                        ├─ RAG: văn bản đã chọn
                                        └─ Hybrid: LoRA + văn bản
                                                  ↓
                                      Qwen3-4B → câu trả lời
```

| Vai trò | Lựa chọn |
|---|---|
| Backbone và teacher đóng băng | `Qwen/Qwen3-4B-Instruct-2507` |
| Student | Cùng Qwen3-4B, gắn LoRA do hypernetwork sinh |
| Sinh câu hỏi tiếng Việt | `Qwen/Qwen3-14B` |
| Embedding | `Qwen/Qwen3-Embedding-0.6B` |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` |
| Hypernetwork khởi tạo | `SakanaAI/doc-to-lora`, `qwen_4b_d2l/checkpoint-20000/pytorch_model.bin` |
| Router | Quy tắc đơn giản và hồi quy logistic làm đối chứng; MLP nhỏ làm ứng viên |
| Môi trường | CPU cục bộ để chuẩn bị và kiểm định; A100 80 GB dự kiến cho lượt GPU được duyệt |

Theo [cấu hình SakanaAI](https://huggingface.co/SakanaAI/doc-to-lora/blob/main/qwen_4b_d2l/args.yaml), lượt 20.000 bước kế thừa `checkpoint-80000`. Dùng checkpoint **sau Stage 2**, khởi tạo optimizer mới. Giữ checkpoint tiếng Việt `pilot/checkpoint-3000` làm đối chứng.

## 3. Phần kế thừa từ paper và phần điều chỉnh

| Hạng mục | Phương án v4 |
|---|---|
| Kiến trúc D2L | Giữ Perceiver, per-layer activations, LoRA rank 8 tại `down_proj`, tokenizer và chat template gốc |
| Self-distillation | Teacher thấy context và câu hỏi; student nhận câu hỏi, tiền tố đáp án và LoRA; chỉ cập nhật hypernetwork |
| Câu hỏi synthetic | Hai lượt 5 + 5 theo Phụ lục B; thay Gemma bằng Qwen3-14B |
| Teacher targets | Qwen3-4B sinh lại đáp án; lưu Top-16 logprobs, giữ token kết thúc, không chuẩn hóa lại Top-16 |
| Huấn luyện gốc | 80.000 bước một chunk, sau đó 20.000 bước random chunking |
| Thích nghi tiếng Việt | Tiếp tục từ checkpoint đã hoàn thành hai giai đoạn; thử lịch rút gọn và so với random chunking ngay từ đầu |
| Đóng góp đề xuất | Chọn LoRA và định tuyến bộ nhớ theo từng truy vấn; cần đối chiếu công trình liên quan trước khi kết luận tính mới |

Paper dùng khoảng 3,2 triệu context độc lập. Các chỉ tiêu dữ liệu, lịch huấn luyện tiếng Việt và cách định tuyến dưới đây là **giả thuyết thực nghiệm của luận văn**.

## 4. ViD2L-Meta v4

### 4.1. Điểm xuất phát và quy mô

Theo [báo cáo CPU v3](vi-meta-training.md), tập tham chiếu cục bộ có 1.437 QA train, 529 QA validation và 7.737 bài Wikipedia chờ xác minh. Có 1.435/1.437 QA train vừa một chunk. Bản công khai `vietdoc_meta_reference` chỉ có 927 QA train và 381 QA validation, thiếu teacher targets cho KL. Các số này chưa phải kết quả v4.

| Cấp | Context độc lập mục tiêu | QA sau lọc mục tiêu |
|---|---:|---:|
| Smoke | 100 | 500–1.000 |
| Pilot | 2.000 | 10.000–20.000 |
| Full | 15.000 | 100.000–120.000 |
| Mở rộng nếu có lợi | 30.000 | 200.000–250.000 |

Đếm riêng số tài liệu, nhóm tài liệu, context duy nhất, QA tham chiếu, QA qua teacher và QA sau packing. Không nhân bản context để đạt quota. Báo cáo thiếu hụt theo nguồn; phê duyệt lại mục tiêu khả thi trước khi chạy full.

### 4.2. Nguồn mục tiêu cho 15.000 context

| Nguồn | Context | Tỷ lệ |
|---|---:|---:|
| Wikipedia tiếng Việt | 5.250 | 35% |
| FineWeb2 tiếng Việt | 4.500 | 30% |
| UIT-ViQuAD2.0 có đáp án | 2.250 | 15% |
| Domain-ViWikiQA | 1.050 | 7% |
| ViBidLQA | 450 | 3% |
| HVU_QA | 450 | 3% |
| Vietnamese_RAG | 300 | 2% |
| Văn bản chuyên ngành có quyền sử dụng | 750 | 5% |
| **Tổng** | **15.000** | **100%** |

Kiểm tra giấy phép, revision, xuất xứ và điều kiện phân phối từng nguồn. Chỉ đưa ViQuAD vào train sau khi xác nhận quyền sử dụng. Giữ toàn bộ ViQuAD train ngoài validation để so sánh công bằng với pilot 3000. Chỉ dùng nội bộ cho nghiên cứu phi thương mại trong phạm vi được phép.

### 4.3. Độ dài và cô lập dữ liệu

| Độ dài context theo tokenizer Qwen, trước khi thêm chat template | Tỷ lệ mục tiêu |
|---|---:|
| 128–256 token | 10% |
| 257–512 token | 25% |
| 513–1.024 token | 35% |
| 1.025–1.536 token | 20% |
| 1.537–2.048 token | 10% |

- Chuẩn hóa NFC, HTML và khoảng trắng; giữ liên kết từ đoạn về tài liệu gốc và vị trí bằng chứng.
- Gộp nhóm theo ID tài liệu, tiêu đề chuẩn hóa và nội dung trùng; đối chiếu cửa sổ 70 từ, thêm 45 từ với Tiny/Stress theo quy trình v3.
- Loại nhóm thuộc benchmark bảo lưu trước khi chia. Chia khoảng 95/5 theo nhóm tài liệu, phân tầng theo nguồn; hướng tới ít nhất 500 QA validation cho pilot/full. Smoke dùng lát cắt nhỏ.
- Giữ riêng dữ liệu phát triển router theo tài liệu. Tách phần học router và phần chọn ngưỡng; không dùng test để tạo nhãn hoặc tinh chỉnh.
- Loại VIMQA multi-hop, QA không có đáp án, ViProbe, ViLongSingleHop, ViLongMultiHop, Enterprise Stress, EnDoc và toàn bộ LooGLE gốc/bản dịch khỏi train. Giữ nguyên bảy benchmark phân tầng và các tập đánh giá hiện có.

## 5. Sinh và kiểm định dữ liệu

### 5.1. Câu hỏi

Với QA có sẵn, giữ nguyên câu hỏi gốc, tối đa 8 câu/context. Với văn bản chưa có QA, Qwen3-14B sinh hai lượt, mỗi lượt tối đa 5 câu. Lượt hai nhận các cặp QA trước để tránh trùng. Mỗi câu có đáp án tham chiếu ngắn và trích dẫn nguyên văn. Chấp nhận ít câu hơn nếu bằng chứng không đủ.

| Loại câu hỏi synthetic | Tỷ lệ định hướng |
|---|---:|
| Truy xuất trực tiếp | 30% |
| Diễn đạt lại | 25% |
| Số liệu, thời gian, thực thể | 20% |
| Điều kiện, quy định, ngoại lệ | 15% |
| Suy luận cục bộ trên cùng bằng chứng | 10% |

Loại câu mơ hồ, trùng, cần nối chuỗi nhiều bằng chứng hoặc dùng kiến thức ngoài. Xác minh nguồn gốc tiếng Việt trước khi sinh; không tự động duyệt bài dịch.

### 5.2. Teacher và schema KL

Qwen3-4B đóng băng, không gắn LoRA, nhận context và câu hỏi theo template gốc. Khởi điểm: `temperature=0.0`, `max_new_tokens=128`, `logprobs=16`, `seed=42`. Dùng đáp án nguồn hoặc đáp án Qwen3-14B để kiểm định. Lưu đáp án và phân phối token do teacher tạo làm mục tiêu học.

Loại mẫu rỗng, lỗi, `finish_reason != "stop"`, sai số liệu/ngày tháng, thiếu căn cứ hoặc từ chối sai. Đưa đáp án có thể tương đương về nghĩa nhưng khác chuỗi vào hàng đợi duyệt riêng. Chỉ giữ khi đã xác minh.

| Cột Distilled Parquet | Điều kiện |
|---|---|
| `ctx_ids` | Token context đúng template |
| `input_ids` | Danh sách chuỗi student theo QA, không chèn nội dung context |
| `response_start_end` | Khoảng `[start, end)` cho từng đáp án, gồm token kết thúc |
| `logprobs_vals` | `float16`, 16 giá trị hữu hạn cho mỗi token đáp án |
| `logprobs_indices` | `int32`, ID hợp lệ, tương ứng với từng giá trị logprob |

Một dòng Raw cho mỗi context, gồm `doc_id`, `context`, `prompts`, `responses`, nguồn, revision, split gốc, lĩnh vực và bằng chứng. Giữ ánh xạ ID riêng từ Raw sang Distilled để truy vết cả những QA bị loại.

```text
data/raw_datasets/
├── vi_meta/v4/
│   ├── manifest.json, report.json, master.jsonl
│   ├── queue.jsonl, provenance.jsonl, rejected.jsonl
│   ├── reference/
│   ├── questions/     (sample.jsonl, decisions.jsonl, estimate.json)
│   └── teacher/       (sample.jsonl, decisions.jsonl, estimate.json)
└── self_gen/Qwen/Qwen3-4B-Instruct-2507/vi_meta_v4/
    ├── train/*.parquet
    ├── validation/*.parquet
    └── report.json
```

## 6. Huấn luyện ViD2L

Với context \(c\), câu hỏi \(q\), hypernetwork sinh \(\Delta\theta_c=H_\phi(c)\). Teacher dự đoán từ \(c,q,y_{<t}\); student dự đoán từ \(q,y_{<t}\) với trọng số \(\theta+\Delta\theta_c\).

Mục tiêu distillation trong repo dùng cross-entropy trên xác suất Top-16 của teacher, cộng regularization L1. Đây là cách triển khai nhánh `use_kl_loss`, không phải giá trị KL đầy đủ trên toàn bộ từ vựng.

$$
\mathcal L_{\mathrm{distill}} =
-\sum_t\sum_{v \in \mathrm{Top16}(P_T^t)}
P_T^t(v)\log P_S^t(v),\qquad
\mathcal L = \mathcal L_{\mathrm{distill}} + 0.1\,\mathcal L_{\mathrm{LoRA-L1}}.
$$

### 6.1. Lịch thử nghiệm

| Giai đoạn | Ngân sách đề xuất | Mục đích |
|---|---:|---|
| Kiểm tra đầu tiên | 1 bước trong smoke | Xác nhận loss, gradient, đóng băng và validation |
| Smoke | 20 bước tổng cộng | Kiểm tra ổn định, VRAM và token thực |
| Pilot | 200–500 bước dự kiến | Chọn learning rate và lịch học theo validation |
| VI-A | 20% ngân sách full | Một chunk; chỉ dùng context vừa 512 token sau định dạng |
| VI-B | 80% ngân sách full | Random chunking trên toàn bộ độ dài hợp lệ |

So sánh VI-A → VI-B với chạy trực tiếp VI-B từ cùng checkpoint, cùng ngân sách token. Chốt số bước theo token khả dụng, lượng dữ liệu lặp lại và đường cong validation. Không áp lịch 80.000 + 20.000 bước huấn luyện gốc cho tập tiếng Việt nhỏ.

### 6.2. Thông số khởi điểm, chưa phải YAML dùng trực tiếp cho trainer

```yaml
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
from_pretrained_checkpoint: qwen_4b_d2l/checkpoint-20000/pytorch_model.bin
resume_from_checkpoint: null
ctx_encoder_type: per_layer_activations
lora_r: 8
target_modules: [down_proj]
use_kl_loss: true
use_per_ctx_average_loss: true
gen_lora_l1_reg_coef: 0.1
max_ctx_chunk_len: 512
max_ctx_chunk_num: 8
min_ctx_chunk_len: 25
strict_ctx_chunk_len: true
num_chunk_probs: {1: 0.5, 2: 0.125, 3: 0.0625, 4: 0.0625, 5: 0.0625, 6: 0.0625, 7: 0.0625, 8: 0.0625}
max_packed_ctx_len: 6144
max_packed_inp_len: 6144
learning_rate: 1.0e-5
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
use_sequence_packing: true
```

Thử `5e-6`, `1e-5`, `2e-5`. Phân bố VI-B là trọng số lấy mẫu trên số chunk khả thi; ghi histogram thực sau packing. Paper báo cáo trên 200.000 context token mỗi lần cập nhật trên 8 GPU. Đo token thực mỗi microbatch rồi chọn gradient accumulation phù hợp với phần cứng và quy mô v4. Ghi rõ chênh lệch với paper.

## 7. Bộ nhớ hybrid thích nghi theo truy vấn

### 7.1. Chọn LoRA

Lưu LoRA, embedding, văn bản và vị trí gốc theo cùng ID đoạn. Truy xuất 20 ứng viên, rerank rồi thử chọn 1–4 LoRA. So sánh thêm K = 6 và 8. Với tài liệu vượt 8 chunk, lập chỉ mục toàn văn và giới hạn số adapter được chọn cho từng truy vấn. Không dùng đáp án để chọn cửa sổ.

Kết quả cũ được ghi nhận trong trao đổi: F1 đạt 60,79% với 1 chunk, 62,31% với 2–4, 22,20% với 6, 2,68% với 7 và 2,99% với 8. Cần đối chiếu log, số mẫu và chạy lại trên cùng câu hỏi trước khi dùng các số này trong luận văn. Kiểm tra riêng tác động của số adapter và độ khó tài liệu.

### 7.2. Router

| Chế độ | Dữ liệu đưa vào Qwen3-4B | Giả thuyết cần kiểm chứng |
|---|---|---|
| ViD2L-only | LoRA đã chọn | Thông tin tập trung, truy xuất tin cậy |
| RAG-only | Đoạn văn nguyên bản | Cần chính xác tên riêng, số liệu, điều khoản |
| Hybrid | LoRA và bằng chứng nguyên văn | Hai dạng bộ nhớ bổ sung cho nhau |

Đặc trưng: điểm embedding và reranker, chênh lệch top-1/top-2, entropy điểm truy xuất đã chuẩn hóa, độ dài câu hỏi, số đoạn liên quan, dấu hiệu số liệu, thời gian và thực thể.

Trên tập phát triển độc lập, chạy ba chế độ cho mỗi câu hỏi và tạo nhãn:

$$
m^*=\arg\max_m [F1_m-\alpha C_m-\beta T_m].
$$

Chuẩn hóa chi phí token \(C_m\) và độ trễ \(T_m\) bằng thống kê tập học router. Chọn \(\alpha,\beta\) trên validation. Khi suy luận, router chỉ thấy đặc trưng truy vấn và truy xuất. Tính riêng chi phí lập chỉ mục, tạo và nạp LoRA để so sánh công bằng khi hỏi một lần hoặc nhiều lần trên cùng tài liệu.

## 8. Thiết kế thực nghiệm

| ID | Phương pháp | Mục đích |
|---|---|---|
| B0 | Qwen không context | Kiến thức nền |
| B1 | Full Context | Khả năng đọc trực tiếp; báo cáo giới hạn độ dài và độ bao phủ |
| B2 | Dense RAG | Truy xuất cơ bản |
| B3 | RAG + reranker | Đối chứng truy xuất mạnh |
| B4 | D2L SakanaAI | Checkpoint gốc |
| B5 | D2L pilot 3000 | Phiên bản tiếng Việt trước |
| B6 | ViD2L | Tác động của continued meta-training |
| B7 | ViD2L + chọn LoRA | Tác động của chọn đoạn theo truy vấn |
| B8 | Hybrid cố định | Tác động của kết hợp bộ nhớ |
| Đề xuất | ViHybrid thích nghi | Tác động của router |

Giữ cùng backbone, điều kiện giải mã, câu hỏi, tài liệu và quy tắc chấm. Với đầu vào vượt giới hạn của một phương pháp, báo cáo độ bao phủ, điểm trên phần chung và quy trình xử lý riêng. Không âm thầm loại mẫu khó.

**Benchmark:** VietDoc Tiny/Small/Medium, Enterprise Stress, ViLongSingleHop, LooGLE-VI ShortDep đã hậu kiểm và EnDoc để đo khả năng duy trì tiếng Anh. Báo cáo riêng từng tập vì có câu hỏi hoặc tài liệu giao nhau. Không tính LongDep multi-hop vào kết quả chính.

**Chỉ số:** Token F1 chính; EM, ROUGE-L F1, ROUGE-L Recall, độ chính xác nhận biết khả năng trả lời và tỷ lệ từ chối sai trên tập có nhãn phù hợp. Đo Recall@K khi có bằng chứng chuẩn, latency P50/P95, TTFT, VRAM đỉnh, token context, dung lượng LoRA, chi phí tạo bộ nhớ và chi phí trung bình theo số truy vấn/tài liệu. Dùng bootstrap ghép cặp theo tài liệu để tính khoảng tin cậy 95% cho chênh lệch chính.

## 9. Checklist triển khai

Đánh dấu khi có bằng chứng kiểm tra. Lưu log, revision, seed, checksum và đường dẫn báo cáo từng lượt. Dùng `uv` cho Python. Không đưa credentials, cache tài liệu, dữ liệu hạn chế hay phiếu duyệt vào Git.

### 1 — Khôi phục đầu vào trên CPU

- [x] Ghi commit nền `57252c2`, revision VietDoc `b927695` và hiện trạng dữ liệu cục bộ.
- [x] Đối chiếu lại 9 Parquet cũ với `configs/vi_meta_local.json`.
- [ ] Khôi phục đúng 13 JSONL benchmark gốc và xác minh SHA-256. Không thay bằng Parquet thiếu metadata.
- [ ] Chốt bản sao ổn định của cả bốn JSONL dịch LooGLE-VI; đối chiếu ID với tài liệu gốc.
- [x] Kiểm kê offline; tải phần thiếu và xác nhận tokenizer đúng revision.
- [ ] Lập manifest, ghi rõ tệp thiếu hoặc sai checksum. Chỉ khóa snapshot khi đủ đầu vào.

### 2 — Chuẩn bị pipeline v4

- [x] Tạo cấu hình nguồn và training riêng cho v4; bảo toàn cấu hình v3 và các benchmark.
- [x] Khóa revision và checksum checkpoint SakanaAI; tách thông tin pilot dùng đối chiếu khỏi checkpoint khởi tạo.
- [ ] Thay Gemma bằng Qwen3-14B trong trình sinh và cấu hình; kiểm tra định dạng đầu ra tiếng Việt.
- [x] Bỏ quota VIMQA và câu hỏi bắt buộc nhiều bằng chứng; kiểm tra luật single-hop.
- [ ] Bổ sung adapter nguồn được phép và cấu hình quota theo cấp smoke/pilot/full.
- [ ] Kiểm tra `inventory.py`, `sources.py`, `prepare.py`, `split.py`, `generate.py`, `distill.py`, `preflight.py` và `release.py` trong `scripts/vi_meta/` đọc đúng cấu hình v4.
- [ ] Chạy kiểm thử hồi quy v3, v4 và kiểm tra benchmark không thay đổi.

### 3 — Dựng ViD2L-Meta-Raw

- [ ] Xác minh giấy phép, xuất xứ, URL và lịch sử tác giả; lập `provenance.jsonl` cho bài đủ điều kiện.
- [ ] Chuẩn hóa, gán ID, lọc trùng, loại nhóm bảo lưu và chia split theo tài liệu.
- [ ] Xác nhận giao nhóm train/validation/test bằng 0; kiểm tra riêng dữ liệu học router.
- [ ] Xuất Raw, hàng đợi sinh, danh sách loại và thống kê theo nguồn, độ dài, số nhóm.
- [ ] Đọc lại Parquet, đối chiếu JSONL, số câu hỏi/đáp án và vị trí bằng chứng.
- [ ] Chốt quy mô khả thi và ngân sách GPU trước khi sinh mẫu.

### 4 — Sinh và duyệt câu hỏi

- [x] Chạy thử riêng Qwen3-14B-AWQ 4-bit trên RTX 3060, hai lượt 5 + 5; kiểm tra tiêu chí trên Wikipedia. Xem [báo cáo chẩn đoán](vi-d2l-smoke.md). Chưa duyệt mở rộng.
- [ ] Khi được phép dùng GPU, sinh mẫu Qwen3-14B theo hai lượt 5 + 5.
- [ ] Kiểm tra `questions/sample.jsonl`; ghi `id`, `signature`, `reviewer`, `ok`, `leak` và lý do khi loại.
- [ ] Duyệt tối đa 50 câu mỗi nhóm; từng nhóm đạt ≥95% và không rò rỉ. Nếu trượt, sửa nguồn hoặc prompt rồi sinh mẫu mới.
- [ ] Đo tốc độ, chi phí và tỷ lệ giữ lại; chỉ mở rộng sau khi duyệt mẫu và ngân sách.

### 5 — Teacher distillation

- [x] Kiểm tra tạm 47 phản hồi ViBidLQA có EOS qua Parquet và loader thật (1.704 vị trí); đối chiếu công thức loss với logits đồng đều.
- [ ] Sinh mẫu bằng Qwen3-4B đóng băng; duyệt riêng từng nguồn theo cùng ngưỡng ≥95%, không rò rỉ.
- [ ] Kiểm tra đáp án, số liệu, từ chối, câu khác cách diễn đạt và căn cứ trực tiếp.
- [ ] Kiểm tra `ctx_ids`, biên response, EOS, Top-16, kiểu dữ liệu, token ID và giá trị hữu hạn.
- [ ] Chạy một batch thật qua loader và kiểm tra loss trên tập smoke trước khi sinh toàn bộ.
- [ ] Xuất train/validation Distilled, checksum, tỷ lệ loại và độ bao phủ so với validation tham chiếu.

### 6 — Huấn luyện ViD2L

- [ ] Chạy preflight theo cấp dữ liệu; xác nhận checkpoint, quota đã duyệt, review, packing và validation có target.
- [ ] Kiểm tra bước đầu: loss KL hữu hạn, gradient ở hypernetwork, backbone và context encoder đóng băng.
- [ ] Hoàn thành smoke 20 bước; ghi histogram chunk, token/bước, VRAM, thời gian và chi phí.
- [ ] Chạy pilot, so sánh learning rate và hai lịch học trong cùng ngân sách token.
- [ ] Chốt số bước, gradient accumulation và tiêu chí dừng sớm trên validation trước khi chạy full.
- [ ] Lưu checkpoint tốt nhất theo validation, cấu hình, log và mã băm.

### 7–8 — Kiểm chứng ViD2L và xây ViHybrid

- [ ] Chạy B0–B6 trên tập phát triển; phân tích F1 theo độ dài và số chunk.
- [ ] Dựng chỉ mục toàn tài liệu, ánh xạ LoRA–đoạn và kiểm tra Recall@K.
- [ ] Chạy B7, B8; đo chi phí lưu, nạp và ghép LoRA.
- [ ] Sinh nhãn router trên dữ liệu phát triển riêng; thử quy tắc, hồi quy logistic và MLP.
- [ ] Khóa router, K, ngân sách, prompt và điều kiện giải mã trước khi mở test.

### 9 — Ablation và benchmark

- [ ] A1: SakanaAI gốc so với ViD2L.
- [ ] A2: CE so với KL trên cùng checkpoint, dữ liệu và ngân sách.
- [ ] A3: QA có sẵn so với QA kết hợp synthetic.
- [ ] A4: Một chunk so với random chunking; so thêm VI-A → VI-B với VI-B trực tiếp.
- [ ] A5: Ghép toàn bộ LoRA trong giới hạn hỗ trợ so với chọn Top-K.
- [ ] A6: K = 1, 2, 4, 6, 8 trên cùng bộ câu hỏi.
- [ ] A7: Hybrid cố định so với hybrid thích nghi.
- [ ] A8: Router theo quy tắc, hồi quy logistic và MLP.
- [ ] Chạy các phương pháp đã khóa trên test; báo cáo riêng tập giao nhau và tài liệu vượt 8 chunk.

### 10 — Phân tích và viết luận văn

- [ ] Lập bảng chất lượng, độ bao phủ, độ trễ, VRAM, chi phí và khoảng tin cậy 95%.
- [ ] Phân tích lỗi truy xuất, nhiễu adapter, sai số liệu, thiếu bằng chứng và chọn sai chế độ.
- [ ] Đối chiếu công trình liên quan; ghi rõ khác biệt với paper và giới hạn của dữ liệu tiếng Việt.
- [ ] Lưu hướng dẫn tái lập, cấu hình cuối và danh sách nguồn. Rà soát quyền trước khi chia sẻ dữ liệu hoặc checkpoint.

## 10. Tài liệu đối chiếu

- [Doc-to-LoRA, Phụ lục B và E](https://arxiv.org/abs/2602.15902) · [Mã nguồn SakanaAI](https://github.com/SakanaAI/doc-to-lora) · [Checkpoint](https://huggingface.co/SakanaAI/doc-to-lora).
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) · [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).
- [VietDoc](https://huggingface.co/datasets/namviet157/VietDoc) · [Hướng dẫn v3](vi-meta-training.md) · [Thiết kế ViD2L-Meta ban đầu](superpowers/specs/2026-12-23-vid2l-meta-design.md).
- [Cấu hình nguồn v3](../configs/vi_meta_sources.json) · [Checksum đầu vào](../configs/vi_meta_local.json) · [Cấu hình training v3](../configs/qwen_4b_d2l_vi_meta.yaml) · [Preflight hiện có](../scripts/vi_meta/preflight.py).
