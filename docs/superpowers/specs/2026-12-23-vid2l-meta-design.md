# ViD2L-Meta — Dataset meta-training tiếng Việt cho Doc-to-LoRA

Ngày: 2026-12-23
Trạng thái: Đang chờ duyệt

## 1. Ý định và lý do

Xây dựng một dataset meta-training tiếng Việt duy nhất, tên **ViD2L-Meta**, để tiếp tục huấn luyện (continued meta-training) hypernetwork Doc-to-LoRA từ checkpoint Qwen3-4B của SakanaAI, theo phương pháp trong Appendix B.1–B.2 của [paper Doc-to-LoRA](https://arxiv.org/abs/2602.15902).

Phiên bản Qwen của paper dùng các nguồn: FineWeb-Edu (sinh câu hỏi), PwC, SQuAD, ROPES, DROP. Trong paper, câu trả lời được **mô hình nền sinh lại** sau khi đọc context, và ở mỗi token lưu **Top-16 logprobs**. Mục tiêu huấn luyện là KL divergence giữa phân phối của teacher (thấy context) và student (Qwen3-4B + LoRA do hypernetwork sinh ra, không thấy context).

VietDoc hiện có nguồn QA tiếng Việt phù hợp nhưng **thiếu dữ liệu teacher (responses + Top-16 logprobs)**. Vì vậy dataset cần được tạo mới thay vì huấn luyện trực tiếp trên các Parquet hiện có.

Phạm vi của đề tài: chỉ **single-hop và wide-context QA**. Không đưa iterative/graph multi-hop, VIMQA, LooGLE LongDep, summarization hay answerability probe vào train.

## 2. Mục tiêu

- Tạo dataset `ViD2L-Meta` đúng định dạng bộ nạp D2L (`self_gen/` + KL Loss) cho Qwen3-4B-Instruct-2507.
- Tận dụng tối đa nguồn QA tiếng Việt đã có trong VietDoc, sau khi kiểm tra trùng lặp và rò rỉ với benchmark test.
- Bổ sung văn bản tiếng Việt đa lĩnh vực và sinh câu hỏi synthetic để tăng số context độc lập.
- Giữ nguyên toàn bộ benchmark hiện có (VietDoc Tiny/Small/Medium, Enterprise Stress, EnDoc, ViProbe, LooGLE-VI) làm tập đánh giá độc lập.
- Có kiểm kê nguồn, chất lượng, rò rỉ và checksum để tái lập thực nghiệm.

## 3. Không mục tiêu

- Không huấn luyện lại D2L từ đầu.
- Không thay đổi kiến trúc hypernetwork, tokenizer hay chat template.
- Không dùng LooGLE-VI, ViLongSingleHop, Enterprise Stress, ViProbe trong train.
- Không đưa câu hỏi unanswerable vào phiên bản đầu khi chưa có thí nghiệm riêng.
- Không tạo pipeline multi-hop.
- Không chỉnh sửa các Parquet benchmark đang công bố.

## 4. Ràng buộc

- Backbone và teacher cố định: `Qwen/Qwen3-4B-Instruct-2507`, teacher đóng băng, không gắn LoRA.
- Checkpoint khởi tạo: `SakanaAI/doc-to-lora` Qwen checkpoint-20000 (Stage 1 của Sakana). Không kế thừa checkpoint pilot 3000 hiện có.
- Dùng `uv` để chạy Python; dữ liệu lưu Parquet (numeric/logprobs) và JSONL (metadata nghiên cứu).
- Cô lập tài liệu tuyệt đối theo `doc_id` giữa train/validation và với mọi tập test.
- Không lưu hoặc công bố token/credentials.
- Giấy phép từng nguồn phải được ghi trong metadata; nguồn không rõ giấy phép không được dùng cho phiên bản công bố.

## 5. Phương án đã cân nhắc

| Phương án | Cách làm | Ưu điểm | Nhược điểm | Kết luận |
|---|---|---|---|---|
| A | Chỉ tận dụng QA có sẵn trong VietDoc, sinh teacher targets | Nhanh, chi phí GPU thấp, dùng dữ liệu đã kiểm định | Ít context độc lập (~756 + nguồn ngoài), thiếu đa dạng văn bản như FineWeb-Edu | Không đủ một mình |
| B | Chỉ xây từ corpus tiếng Việt + synthetic QA | Đa dạng context, tương đồng paper nhất | Chi phí sinh câu hỏi và teacher cao; bỏ phí nguồn QA đã có; chất lượng QA synthetic cần kiểm định | Không cho phiên bản đầu |
| **C (đã chọn)** | Bắt đầu bằng QA VietDoc hiện có, sau đó mở rộng bằng văn bản tiếng Việt + synthetic QA | Kiểm chứng KL Loss sớm, tận dụng dữ liệu đã có, mở rộng dần lên 10.000–30.000 context | Hai nhánh dữ liệu cần hai chuẩn bị chất lượng khác nhau | **Chọn** |

Lý do chọn C: giảm rủi ro kỹ thuật (xác minh định dạng `logprobs_vals`/`logprobs_indices` và KL Loss trên dữ liệu nhỏ trước), đồng thời vẫn đạt quy mô context cần cho meta-training khi bổ sung synthetic.

## 6. Quyết định chính

Các mục ghi "(đề xuất)" là lựa chọn của người viết thiết kế và có thể điều chỉnh.

### 6.1. Cấu trúc hai phiên bản dữ liệu

1. **Raw** (`ViD2L-Meta-Raw`): QA tiếng Việt kèm metadata nghiên cứu, chưa token hóa; dùng để kiểm định, lọc và tái lập.
2. **Distilled** (`ViD2L-Meta`): dữ liệu đã token hóa đúng định dạng `self_gen` (ctx_ids, input_ids, response_start_end, logprobs_vals, logprobs_indices), dùng trực tiếp cho trainer.

### 6.2. Phân bổ nguồn (đề xuất, mục tiêu Full 10.000 context)

| Nguồn | Context mục tiêu | Tỷ lệ |
|---|---:|---:|
| Wikipedia VI + synthetic QA | 3.000 | 30% |
| FineWeb2 VI + synthetic QA | 2.000 | 20% |
| UIT-ViQuAD2.0 (answerable) | 2.500 | 25% |
| Domain-ViWikiQA | 1.000 | 10% |
| ViBidLQA | 700 | 7% |
| HVU_QA | 300 | 3% |
| ViSecQA | 200 | 2% |
| Vietnamese_RAG | 300 | 3% |
| **Tổng** | **10.000** | **100%** |

Quy mô thực tế phụ thuộc số context hợp lệ sau lọc trùng. Không nhân bản context để đạt quota.

### 6.3. Quy mô ba cấp

| Cấp | Context | QA mục tiêu | Mục đích |
|---|---:|---:|---|
| Smoke | 100 | 500–1.000 | Kiểm tra pipeline, loader, KL Loss |
| Pilot | 2.000 | 10.000–20.000 | Kiểm chứng continued meta-training |
| Full | 10.000 (tối đa 30.000) | 50.000–300.000 | Thực nghiệm luận văn |

### 6.4. Chia split (đề xuất)

- Chia theo `doc_id`, tỷ lệ train/validation khoảng 95/5, phân tầng theo nguồn để validation đại diện.
- Validation tối thiểu khoảng 500 QA; smoke có thể dùng slice nhỏ của validation.
- Không tài liệu nào xuất hiện ở cả hai split.
- Mọi `doc_id` của benchmark bảo lưu bị loại khỏi train và validation trước khi chia.

### 6.5. Lọc unanswerable

- Chỉ dùng QA answerable trong phiên bản đầu.
- 9.216 QA unanswerable của ViQuAD2.0 được lưu riêng, không đưa vào ViD2L-Meta.
- Mẫu QA synthetic phải kiểm tra có bằng chứng trực tiếp trong context.

### 6.6. Số câu hỏi mỗi context

- Nguồn QA có sẵn: giữ tối đa 8 câu hỏi/context, ưu tiên 3–8 câu nếu đủ; không tự sinh thêm câu hỏi để lấp số lượng.
- Nguồn văn bản synthetic: sinh tối đa 10 câu hỏi/context theo hai lượt (5 + 5), chấp nhận số ít hơn nếu văn bản không đủ thông tin.
- Mỗi context được lưu một bản ghi; QA là danh sách trong bản ghi.

### 6.7. Độ dài context (đề xuất cho corpus tiếng Việt)

| Độ dài context | Tỷ lệ mục tiêu |
|---|---:|
| 128–256 tokens | 10% |
| 257–512 tokens | 25% |
| 513–1.024 tokens | 35% |
| 1.025–1.536 tokens | 20% |
| 1.537–2.048 tokens | 10% |

Đây là phân bố đề xuất; cần kiểm tra khả dụng thực tế của nguồn trước khi cố định. Không ép tài liệu dài 4K–76K vào train; random chunking 1–8 chunk học khả năng ghép adapter, tài liệu dài được đánh giá riêng.

## 7. Quy trình sáu giai đoạn

### Giai đoạn 0 — Kiểm kê

- Liệt kê nguồn, số context độc lập và số QA khả dụng ngoài các tài liệu đã dùng cho test.
- Ghi vào `source_inventory.json` kèm URL, revision, giấy phép, lĩnh vực.

### Giai đoạn 1 — Chuẩn hóa và cô lập

- Chuẩn hóa Unicode NFC, làm sạch HTML/khoảng trắng.
- Gán `doc_id` ổn định và giữ liên kết `source_repo`, `source_revision`, `source_split`.
- Loại trùng context/QA; xây chỉ mục tài liệu benchmark và loại khỏi train/validation.
- Chia split theo `doc_id`, xuất `leakage_report.json`.

### Giai đoạn 2 — Raw QA datasets

- Chuẩn hóa ViQuAD2.0 (answerable), Domain-ViWikiQA, ViBidLQA, HVU_QA, ViSecQA, Vietnamese_RAG thành `ViD2L-Meta-Raw` với schema `doc_id, context, prompts, responses` (+ metadata).
- Thêm trường metadata QA: `is_impossible`, `evidence` khi có, `source`.
- Từ chối các QA không xác định được giới hạn single-hop.

### Giai đoạn 3 — Synthetic QA (nhánh văn bản tiếng Việt)

- Thu thập đoạn văn từ Wikipedia VI, FineWeb2 VI (và nguồn pháp luật/hành chính nếu giấy phép cho phép).
- Sinh câu hỏi hai lượt bằng vLLM (Qwen model sinh câu hỏi, đề xuất Qwen3-8B/14B hoặc Qwen3-4B nếu tiết kiệm), prompt tiếng Việt yêu cầu câu hỏi có bằng chứng trực tiếp, không trùng lặp, không multi-hop.
- Loại QA không có bằng chứng trong context, trùng lặp, hoặc mơ hồ.

### Giai đoạn 4 — Teacher targets (Qwen3-4B-Instruct-2507)

- Teacher nhận context + câu hỏi trong template chuẩn của repo; sinh câu trả lời ngắn (đề xuất `max_new_tokens=128`, `temperature=0.0`).
- Ghi `logprobs_vals` (float16) và `logprobs_indices` (int32) cho K=16 token mỗi bước.
- Bỏ mẫu có `finish_reason != stop`, rỗng hoặc lỗi.
- Rà soát chất lượng teacher (sai số/ngày, trả lời bằng kiến thức ngoài, từ chối câu answerable) và ghi tỷ lệ bị loại vào `quality_report.json`.

### Giai đoạn 5 — Xuất và kiểm định

- Xuất Raw Parquet (train/validation) và Distilled `self_gen` Parquet.
- Kiểm tra: số prompts = số responses; không NaN; mọi token ID hợp lệ; độ dài logprobs khớp độ dài response; dữ liệu token hóa khớp chat template của Qwen3-4B.
- Chạy thử một batch qua loader với `use_kl_loss: true` để xác nhận KL Loss hoạt động trước khi sinh toàn bộ.

### Giai đoạn 6 — Lưu trữ

Cấu trúc trên Hugging Face `namviet157/VietDoc` (đề xuất, giữ nguyên các thư mục hiện có):

```text
namviet157/VietDoc
├── vi_data/
│   └── vid2l_meta_raw/{train,validation}/data.parquet
├── self_gen/
│   └── Qwen/
│       └── Qwen3-4B-Instruct-2507/
│           └── ViD2L-Meta/{train,validation}/*.parquet
└── metadata/
    └── vid2l_meta/
        ├── statistics.json
        ├── source_inventory.json
        ├── source_revisions.json
        ├── teacher_config.json
        ├── leakage_report.json
        ├── quality_report.json
        └── checksums.json
```

Đường dẫn `self_gen/Qwen/Qwen3-4B-Instruct-2507/ViD2L-Meta` khớp quy tắc của bộ nạp: `self_gen/{org}/{model}/{dataset}/{split}/*.parquet`. Cần kiểm tra trước khi publish rằng loader đọc được đúng thư mục này (nếu Hub ánh xạ khác, điều chỉnh tên thư mục, không sửa loader).

## 8. Schema dữ liệu

### Raw Parquet

| Trường | Kiểu |
|---|---|
| `context` | string |
| `prompts` | list[string] |
| `responses` | list[string] (đáp án chuẩn nguồn hoặc câu trả lời teacher, tùy phiên bản) |
| `doc_id` | string |
| `source` | string |
| `source_revision` | string |
| `domain` | string |
| `is_impossible` | bool |

Metadata JSONL riêng (hoặc cột phụ): `evidence`, `evidence_start`, `evidence_end`, `context_tokens`, `book`, `is_translated`.

### Distilled Parquet (tương thích `self_gen/`)

| Trường | Kiểu |
|---|---|
| `ctx_ids` | list[int] |
| `input_ids` | list[list[int]] |
| `response_start_end` | list[list[int]] |
| `logprobs_vals` | list[list[list[float16]]] |
| `logprobs_indices` | list[list[list[int32]]] |

Quy ước token hóa: tái sử dụng logic trong `data/self_generate_qa.py` (xác định `sys_start`, `q_start`, `res_start`, `res_end` trên cùng tokenizer/chat template) để bảo đảm student input không chứa context.

## 9. Cấu hình huấn luyện dự kiến

Tạo file config mới (không sửa `configs/qwen_4b_d2l_vi.yaml` hay config gốc), dựa trên `configs/main_exp/qwen/self_gen_lv1_closed_qa_1_l2l.yaml`:

- `use_kl_loss: true` (bắt buộc có logprobs).
- `use_per_ctx_average_loss: true`, `gen_lora_l1_reg_coef: 0.1`.
- `lora_r: 8`, `target_modules: [down_proj]`.
- `max_ctx_chunk_len: 512`, `max_ctx_chunk_num: 8`, `min_ctx_chunk_len: 25`.
- `num_chunk_probs` theo phân bố Stage 2 curator (50% một chunk; phần còn lại chia đều 2–8 chunk), có thể thử `num_chunk_probs` riêng cho tiếng Việt ở pilot.
- `from_pretrained_checkpoint` trỏ checkpoint SakanaAI Qwen, không tiếp tục từ pilot.
- `train_ds_names` trỏ `self_gen/Qwen/Qwen3-4B-Instruct-2507/ViD2L-Meta`; `val_ds_names` trỏ split validation.
- Learning rate, số bước và gradient accumulation chốt sau khi đo số context/QA thực tế; bắt đầu từ giá trị paper/script (`lr ~2e-5`, batch token theo paper) và kiểm chứng bằng pilot.

## 10. Phân công môi trường

| Công việc | Local | Vast.ai A100 80GB |
|---|:---:|:---:|
| Tải, kiểm kê, chuẩn hóa, chia split | ✅ | |
| Sinh synthetic QA và teacher logprobs (vLLM) | Có thể (nếu GPU đủ) | ✅ |
| Kiểm tra Parquet, checksum, rò rỉ | ✅ | |
| Smoke test loader/KL Loss | | ✅ |
| Continued meta-training | | ✅ |
| Đánh giá baseline | ✅ | ✅ |

## 11. Điều chỉnh đề xuất so với trao đổi trước

- Sửa cách lưu dữ liệu distilled: dùng schema token hóa thật của `data/self_generate_qa.py` (`ctx_ids`, `input_ids`, `response_start_end`, `logprobs_vals`, `logprobs_indices`), không dùng schema giả định `context/prompts/responses/logprobs_*`.
- Không áp đặt tỷ lệ unanswerable 80/20 trong phiên bản đầu; giữ answerable, tách unanswerable cho thí nghiệm riêng.
- Dataset tách Raw (dễ đọc/kiểm định) và Distilled (đúng loader).

## 12. Những gì còn lại cho builder

- Xác nhận đường dẫn Hub thực tế cho `self_gen/` khi tải qua `huggingface_hub` và điều chỉnh tên thư mục nếu cần.
- Kiểm kê thực tế số context/QA hợp lệ của từng nguồn sau lọc trùng và bảo vệ test; có thể phải điều chỉnh phân bổ nguồn.
- Chọn model sinh câu hỏi synthetic trong giới hạn GPU hiện có.
- Xác nhận tokenizer/chat template Qwen3-4B tạo ra `input_ids` và `response_start_end` đúng như `self_generate_qa.py` mong đợi.
- Chốt siêu tham số continued meta-training sau smoke test.

## Phụ lục — Quyết định cần người dùng xác nhận

1. Chấp thuận việc tách Raw + Distilled và tên `ViD2L-Meta` / `ViD2L-Meta-Raw`.
2. Chấp thuận phân bổ nguồn mục tiêu (bảng 6.2) và quy mô ba cấp (bảng 6.3), dù số thực tế có thể thấp hơn.
3. Chấp thuận giữ LooGLE-VI và các tập dài làm test độc lập, không đưa vào train.
4. Chấp thuận việc sinh synthetic QA chỉ cho nhánh văn bản tiếng Việt, còn QA có sẵn giữ nguyên câu hỏi.
