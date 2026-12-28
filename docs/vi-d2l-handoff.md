# Bàn giao ViD2L v4: trạng thái và việc tiếp theo

Cập nhật: 28/12/2026. Nhánh làm việc: `feat/gemma4-generator`, đã push lên GitHub, chưa merge vào `vn`. Commit mã nguồn đã kiểm thử: [`2df5010`](https://github.com/VietDocMemory/doc-to-lora/commit/2df5010e80cd95a0a5643cd3fef7b4e3cf125f0d).

Tài liệu này là điểm bắt đầu cho agent làm việc ở máy khác. Đọc hết mục **Cổng chặn** trước khi sửa mã hoặc chạy GPU. Chi tiết thí nghiệm theo thời gian nằm ở [vi-d2l-smoke.md](vi-d2l-smoke.md); quy trình chung nằm ở [vi-meta-training.md](vi-meta-training.md).

## 1. Tóm tắt một phút

- Ưu tiên hiện tại là **hoàn thiện D2L trước**. Tạm gác LooGLE-VI, Hybrid và benchmark.
- **Chưa chạy training**, chưa có checkpoint mới, chưa thuê GPU, chưa upload hoặc công bố dữ liệu.
- Kết quả CPU tại `2df5010`: **146 test passed**, 8 cảnh báo `DeprecationWarning` từ `datasets`. Đã kiểm tra cả hai lượt prompt với processor thật của Gemma 4. Chưa chạy suy luận BF16 trên GPU thuê.
- Trên máy trước, `preflight --run v4_smoke --steps 1` trả `ready: False`, `blockers: ['teacher_report']`. Máy hiện tại thiếu dữ liệu smoke và checkpoint nên chưa chạy lại preflight.
- **Còn việc khử trùng câu hỏi:** khác biệt khoảng trắng trước dấu câu có thể tạo hai ID cho cùng một câu. Xem [ví dụ và tiêu chí kiểm thử](vi-d2l-smoke.md#khử-trùng-câu-hỏi).
- Nút thắt **không phải model sinh câu hỏi**. Nút thắt là quy trình chấp nhận đáp án teacher và phê duyệt của con người: chưa có mẫu teacher mới đạt ngưỡng, chưa có 500 QA train, và chưa có phiếu duyệt độc lập.
- Việc tiếp theo là chuẩn bị hồ sơ để **người dùng/người kiểm tra quyết định** chính sách lọc teacher và cách bổ sung đủ 500 QA. Không tự sửa bộ lọc, không tự ký phiếu, không hạ ngưỡng để preflight qua.

## 2. Phạm vi và quyết định đã khóa

### Phạm vi

- Chỉ single-hop và wide-context QA. Không làm iterative/graph multi-hop.
- Giữ nguyên 7 benchmark phân tầng VietDoc/EnDoc, dữ liệu v3 và tập đánh giá. Không đưa LooGLE-VI, ViLongSingleHop, ViLongMultiHop, Enterprise Stress, ViProbe, EnDoc hoặc VIMQA multi-hop vào train.
- Smoke `v4_smoke` chỉ dùng ViBidLQA gốc; không phụ thuộc bản dịch LooGLE-VI. Tập này có 628 QA train/100 ngữ cảnh/7 nhóm và 32 QA validation/32 ngữ cảnh/20 nhóm, không chung nhóm. SHA-256 `master.jsonl`: `8b1e7355021d5c7a36622fcea59faee44b19ef89bba21f97464b0c10515d9c4b`.
- Không dùng dữ liệu Wikipedia chẩn đoán để train hoặc sinh target KL khi chưa có kiểm toán nguồn và phê duyệt riêng.

### Cấu hình mô hình dự kiến

| Thành phần | Lựa chọn |
|---|---|
| Question Generator cho pilot/full mới | `google/gemma-4-12B-it` BF16, [cấu hình riêng](../configs/vi_meta_gemma4.json), dự kiến GPU thuê A100 80 GB |
| Generator đối chứng | Gemma 4 QAT Q4_0 và Qwen3-14B-AWQ trên `wiki100_v4`; chưa có kết quả BF16 |
| Teacher đóng băng | `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Student/backbone | Qwen3-4B-Instruct-2507 |
| Hypernetwork | SakanaAI `qwen_4b_d2l/checkpoint-20000/pytorch_model.bin`, revision `7514da3cf18439265aef805f2a00170199e44456`, SHA-256 `6438b46c828dd3b5f88f21add0f7f5cacc7994d47bf15eda266786a506044591` |
| Kiến trúc | Perceiver 9 block, 8 latent query, LoRA `r=8` trên `down_proj`, L1 `0.1`, per-context average, KL Top-16 không chuẩn hóa lại, tối đa 512 token/chunk, tối đa 8 chunk |
| Học | LR smoke/pilot `1e-5`; smoke tối đa 20 bước; SakanaAI dùng LR `2e-5` và gradient accumulation 16 |

Các revision, SHA và ngưỡng đã khóa nằm trong [configs/vi_meta_v4.json](../configs/vi_meta_v4.json). Không đổi chúng khi chưa có yêu cầu rõ ràng và chưa tạo lại dữ liệu/chữ ký.

## 3. Kết quả hiện có

### So sánh generator trên 100 bài `wiki100_v4`

Cùng 100 bài, cùng chỉ dẫn tiếng Việt, 2 lượt × tối đa 5 QA, nhiệt độ 0, seed 42, tối đa 1.024 token đầu ra. Các cấu hình dùng engine/template/lượng tử hóa khác nhau, nên đây là so sánh triển khai cục bộ, không phải thí nghiệm tách riêng một biến.

| Cấu hình | Thời gian | Lỗi JSON/200 | QA qua lọc chặt | Bài có QA/100 |
|---|---:|---:|---:|---:|
| Gemma-4-12B-IT QAT Q4_0 | 883,41 giây | 0 | **580** | **96** |
| Qwen3-14B-AWQ | 1.574,55 giây | 2 | 517 | 87 |
| Gemma-3-12B-IT Q4_K_M | 1.042,98 giây | 70 | 78 | 18 |

- Gemma 3 sau chuẩn hóa riêng dấu `?,`/`?;` lên 306 QA/64 bài; đây là chẩn đoán, không sửa bộ lọc production.
- Gemma 4 có sản lượng tốt nhất nhưng rà soát AI 50 mẫu đối chiếu chỉ đạt tối đa **46/50** (chưa đạt 48/50). Các nghi vấn: nhầm thời gian sáng tác/phổ biến, hỏi “cánh mấy” nhưng đáp hướng, lộ tên ca khúc trong câu hỏi, hỏi hai ý nhưng trả một ý. Đây **không phải** phiếu duyệt của người.
- Đã chọn Gemma 4 bản gốc cho production. Cần đo chất lượng, tốc độ và chi phí của BF16 trên tập mới. Kết quả QAT phía trên chỉ dùng đối chiếu.
- Dữ liệu Gemma 4/Qwen/Gemma 3 chỉ là chẩn đoán, **chưa sinh KL** và không đưa vào train. Tệp chính:
  `data/raw_datasets/vi_meta/v4_inventory/wiki100_v4/gemma4_12b_qat/report.json`,
  `candidates.jsonl`, `paired50.jsonl`, `sample50.jsonl`.
- Giấy phép/provenance cần kiểm lại trước khi chọn production hoặc công bố: bản Gemma 4 QAT dùng trọng số Google `google/gemma-4-12B-it-qat-q4_0-gguf`, revision `29d097773436b69ff9feafd636ab4cf873786537`, SHA-256 `93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b`; Gemma 3 dùng GGUF Unsloth `d15e4c7dc21dc55d56bf8549db57a71ad8a2a35d`, SHA-256 `15b8fd9d8672cd4240c178c217ca781409291f34e353d2e913b29c7602ceb3ff`, metadata giấy phép `gemma`.

### Teacher và lý do chưa đạt cổng

| Thí nghiệm | Kết quả | Ý nghĩa |
|---|---|---|
| Mẫu teacher đầu tiên `v4_smoke/teacher/` | 50 phản hồi, 47 hoàn chỉnh, 2 khớp chuỗi | Tối đa 47/50, không thể đạt 48/50 dù duyệt tất cả |
| `filter_v1` (50 câu train mới) | 50 target hoàn chỉnh, 3 Exact Match, 1.637 vị trí Top-16 | Không đủ độ phủ nếu giữ quy tắc hiện tại |
| `bid_v2` (50 câu hỏi train mới) | Prompt gốc: 50 hoàn chỉnh, 6 Exact Match; prompt `legal`: 48 hoàn chỉnh, 15 Exact Match | Có 100 mục A/B trong `review.md`/`blank_review.jsonl`, **chưa có phiếu người** |
| Giới hạn quota từ 3 mẫu đã quan sát | Nếu dùng lại phản hồi đã xem: tối đa `11 + (628 − 149) = 490` QA train khớp | Thiếu ít nhất 10 QA so với ngưỡng 500; chưa chạy mở rộng |

Lưu ý: Exact Match chuỗi chuẩn hóa đang là điều kiện production trong `scripts/vi_meta/distill.py`. Paper Doc-to-LoRA không yêu cầu Exact Match để duyệt target; Qwen3-4B thường trả lời dài. Đã có bằng chứng dạng chẩn đoán rằng bộ lọc này bỏ cả câu trả lời có căn cứ nhưng diễn đạt khác. **Chưa được tự đổi quy tắc production**; mọi thay đổi cần quyết định của người dùng, thí nghiệm mới và kiểm định độc lập.

## 4. Cổng chặn bắt buộc

Không được vượt bất kỳ cổng nào dưới đây:

1. **Duyệt của con người.** Ngưỡng là ≥95% theo từng nhóm (với nhóm 50 câu tương đương ≥48/50), không rò rỉ đáp án, mọi câu bị loại phải có lý do. Phiếu `decisions.jsonl` phải do người kiểm tra điền. Agent chỉ được rà soát, giải thích và tạo bản trống; không được bịa `reviewer`, tự đặt `ok: true` hoặc sửa phiếu cũ.
2. **Đủ quota.** Smoke cần ≥500 QA train được teacher giữ và ≥1 QA validation; preflight phải kiểm tra được dữ liệu đóng gói. Trước mắt chưa có cách nào đạt 500 nếu vẫn giữ nguyên bộ lọc và chỉ dùng lại các phản hồi đã quan sát.
3. **Không sửa khóa chữ ký.** `scripts/vi_meta/distill.py`, `review.py`, `preflight.py`, `wiki_screen.py`, `wiki_strict.py`, `wiki_sample.py` và cấu hình v4 đang gắn chữ ký/receipt. Sửa mã làm chữ ký cũ không còn hợp lệ. Nếu người dùng phê duyệt đổi chính sách, phải làm thành thay đổi riêng, có test, bằng chứng trước/sau, sinh mẫu mới và xin duyệt lại; không tái sử dụng phiếu cũ.
4. **Không chạy training trước preflight của chính lượt đó.** Chỉ chạy `train.py` khi lệnh preflight vừa chạy trả `ready: True`.
5. **Không tự ý chi tiền hoặc công bố.** Đã push mã, kiểm thử và tài liệu. Chưa thuê GPU hoặc công bố dữ liệu/checkpoint. Cần người dùng đồng ý ngân sách trước khi thuê GPU, mở rộng hoặc huấn luyện. Chỉ dùng nguồn và giấy phép đã cho phép.
6. **Không trộn benchmark vào train.** Các bộ đánh giá bị khóa và đang tạm gác cùng LooGLE-VI/Hybrid.

## 5. Việc cần làm, theo thứ tự

### Bước 0. Xác minh môi trường và dữ liệu cục bộ

Từ gốc repo, dùng môi trường `uv` hiện có (không chạy `uv sync` tùy tiện nếu phụ thuộc nền tảng chưa khớp):

```bash
export PYTHONPATH=src          # PowerShell: $env:PYTHONPATH='src'
uv run --no-sync python -m pytest -q
uv run --no-sync python -m scripts.vi_meta.preflight --run v4_smoke --steps 1
```

Lần chạy 146 test trên Windows dùng môi trường CPU tạm với Python 3.13.5 và `PYTHONPATH=src`. Nếu preflight báo `cpu_snapshot` hoặc `checkpoint`, kiểm tra dữ liệu và revision theo mục 6. Kiểm tra đầu vào Gemma trên máy này dừng ở `v4_inventory/wiki100/audit.json` bị thiếu.

Kiểm tra ngay các đường dẫn cục bộ ở mục 6. Nếu thiếu dữ liệu, dừng lại và báo người dùng chép nguyên thư mục; không tự sinh lại đè lên snapshot đã khóa.

### Bước 1. Chuẩn bị hồ sơ quyết định cho người dùng (việc chính tiếp theo)

Chưa sửa mã production. Đọc và tóm tắt ngắn gọn cho người dùng:

- Bằng chứng từ `v4_smoke/teacher/sample.jsonl`, `v4_smoke/experiments/bid_v2/review.md` và `blank_review.jsonl`.
- Vì sao bộ lọc Exact Match làm thiếu quota (tối đa 490 < 500), trong khi paper không bắt buộc Exact Match và một số câu trả lời dài có căn cứ bị loại.
- Hai hướng cần người dùng chọn:
  - **A. Giữ Exact Match.** Cần bổ sung nguồn/tập QA đủ lớn từ nguồn được phép, chọn mẫu mới và duyệt lại; không nới ngưỡng 500 hay tái sử dụng dữ liệu test.
  - **B. Đổi sang chấp nhận tương đương ngữ nghĩa có kiểm soát.** Cần người dùng phê duyệt chính sách, mô tả tiêu chí, viết test, sinh mẫu mới, người kiểm tra độc lập duyệt lại. Vẫn giữ ≥95%, ≥48/50, 500 QA train, validation và preflight.
- Đề nghị người dùng chỉ định **người kiểm tra độc lập** và xác nhận ngân sách GPU. Hỏi rõ: chọn hướng A hay B, ai duyệt, có cho phép dùng GPU/chi phí hay không.

Có thể chuẩn bị bản tóm tắt và câu hỏi, nhưng **không điền thay phiếu**, không ghi `reviewer`, không đổi ngưỡng.

### Bước 2. Nếu người dùng phê duyệt thay đổi chính sách

Chỉ khi đã có quyết định rõ ràng:

1. Lưu trữ nguyên `data/raw_datasets/vi_meta/v4_smoke/teacher/` và các thư mục `experiments/` trước khi sinh mẫu mới. Không ghi đè mẫu cũ; lưu ý `distill --mode sample` có thể ghi đè `teacher/sample.jsonl`, `teacher/batch.json` và `sample_targets.jsonl`.
2. Tạo thay đổi mã riêng (ví dụ ngoài `v4_smoke` hoặc qua cơ chế versioning do người dùng chọn), bổ sung test cho trường hợp tương đương, câu rò rỉ, câu thiếu căn cứ và việc từ chối chữ ký cũ.
3. Ghi lại lý do, phạm vi ảnh hưởng và bằng chứng trước/sau. Không sửa file wiki đã khóa cho mục tiêu này.
4. Sinh mẫu teacher mới bằng môi trường Linux/WSL có vLLM (xem `docs/vi-d2l-smoke.md`, mục “Chạy thử”); chỉ chạy khi người dùng đã cho phép dùng GPU:

```bash
uv run --no-sync python -m scripts.vi_meta.distill --run v4_smoke --mode sample
```

5. Đưa `sample.jsonl` cho người kiểm tra độc lập. Phiếu phải khớp chữ ký mẫu và ghi rõ lý do từng câu loại. Không tự duyệt, không dùng lại phiếu cũ.
6. Chỉ sau khi mẫu đạt ngưỡng và người dùng duyệt chi phí mới chạy expand. Lệnh dưới đây cần biến `HOURLY` theo giá GPU đã được duyệt:

```bash
uv run --no-sync python -m scripts.vi_meta.distill --run v4_smoke --mode expand --hourly "$HOURLY"
```

### Bước 3. Chạy smoke sau khi preflight sẵn sàng

Chỉ chạy khi lệnh preflight của chính lượt đó trả `ready: True` (với checkpoint đúng SHA):

```bash
uv run --no-sync python -m scripts.vi_meta.preflight --run v4_smoke --steps 1
uv run --no-sync python train.py --config=data/raw_datasets/vi_meta/v4_smoke/train.yaml
```

Sau bước 1 phải kiểm tra: KL hữu hạn và dương, gradient chảy vào hypernetwork, base và context encoder đóng băng, validation có target, VRAM ổn định. Đạt rồi mới tạo preflight mới với `--steps 20` và khởi động lượt mới từ checkpoint SakanaAI gốc. Không dùng bước thử để báo điểm benchmark. Giữ checkpoint gốc 20000 và pilot VietDoc 3000 làm đối chứng.

### Thử Gemma 4 BF16 trước pilot/full

Đã chuẩn bị [prompt tiếng Việt](../scripts/vi_meta/gemma4.py) và [quy trình kiểm tra 100 bài mới](vi-d2l-smoke.md#gemma-4-bf16). Cần khôi phục lịch sử `wiki100` đến `wiki100_v4`, chuẩn bị `wiki100_v5`, duyệt nguồn và xác nhận ngân sách trước khi thuê. Dữ liệu chẩn đoán dừng trước KL. Bước 1 về teacher vẫn cần quyết định riêng.

## 6. Dữ liệu, artifact và giới hạn của Git

Các thư mục dữ liệu/checkpoint đều bị `.gitignore` loại khỏi Git. **Push/pull chỉ mang theo mã, test, cấu hình và tài liệu**, không mang dữ liệu thực nghiệm hay trọng số.

| Thành phần | Vị trí tương đối | Có trong Git? |
|---|---|---|
| Mã, test, cấu hình, tài liệu | `scripts/vi_meta/`, `tests/`, `configs/`, `docs/` | Có (trừ file mới chưa commit) |
| Snapshot smoke, teacher, thí nghiệm | `data/raw_datasets/vi_meta/v4_smoke/` | Không |
| Kho 100 bài và kết quả generator | `data/raw_datasets/vi_meta/v4_inventory/wiki100_v4/` | Không |
| Script trial Gemma | `data/raw_datasets/vi_meta/v4_inventory/gemma_trial.py` | Không (nằm trong thư mục bị ignore) |
| Checkpoint/args SakanaAI | `qwen_4b_d2l/` | Không |
| Model cache, llama-server, tokenizer cache | ngoài repo hoặc `~/.cache/huggingface/` | Không |
| Bản dịch LooGLE-VI tạm gác | `../translate-dataset/loogle-vi/` | Không, ngoài repo |

Khi chuyển máy, cần chép thủ công nguyên các thư mục cần tiếp tục, giữ đúng đường dẫn tương đối, rồi kiểm tra checksum/manifest trước khi dùng. Cụ thể cho D2L:

- `data/raw_datasets/vi_meta/v4_smoke/` gồm `master.jsonl`, `report.json`, `teacher/`, `experiments/bid_v2/` và `experiments/filter_v1/`. Không chép `v4_smoke_first_build/` trừ khi cần đối chiếu; không đưa `v4_smoke.zip`/`.tar` lên Git.
- `data/raw_datasets/vi_meta/v4_inventory/wiki100_v4/` gồm `articles.jsonl`, `audit.json`, `screen_config.json`, `awq14/`, `gemma12_q4/`, `gemma4_12b_qat/`.
- `qwen_4b_d2l/checkpoint-20000/pytorch_model.bin` và `qwen_4b_d2l/args.yaml`; kiểm SHA-256 theo bảng cấu hình trước khi chạy preflight.
- Gemma 4 QAT GGUF tại cache Hugging Face, file `gemma-4-12b-it-qat-q4_0.gguf`, SHA-256 `93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b`; llama-server trong `gemma_trial.py` đang trỏ tới đường dẫn tuyệt đối của máy cũ, cần sửa khi chạy máy mới. Không cần chạy lại Gemma để xử lý cổng teacher.
- Không chuyển hoặc commit file chứa bí mật, phiếu cá nhân hay dữ liệu chưa kiểm tra giấy phép.

## 7. Tiêu chí biết đã xong việc

- Có quyết định bằng văn bản của người dùng về chính sách teacher và nguồn bổ sung QA (hoặc xác nhận giữ Exact Match cùng kế hoạch đủ 500 QA).
- Có mẫu teacher mới, được người kiểm tra độc lập phê duyệt ≥95% mỗi nhóm, không rò rỉ, phiếu khớp chữ ký.
- Có báo cáo teacher đạt ≥500 QA train và ≥1 QA validation; preflight trả `ready: True` mà không bị ép qua cổng.
- Smoke 1 bước chạy thành công trên GPU được phép và vượt các kiểm tra kỹ thuật; sau đó mới preflight `--steps 20`.
- Mọi kết quả, giới hạn, nguồn dữ liệu và thay đổi chính sách được ghi lại trong `docs/vi-d2l-smoke.md` (và cập nhật bàn giao này nếu trạng thái thay đổi). Không tuyên bố hoàn tất D2L/hybrid hoặc báo điểm benchmark từ smoke.
