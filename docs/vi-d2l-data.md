# Dữ liệu D2L tiếng Việt (`vietdoc_v1`)

Cập nhật 31/12/2026. Hướng hiện tại: train tiếp checkpoint `qwen_4b_d2l` của SakanaAI trên tiếng Việt.

## Quy trình

Làm theo bài báo Doc-to-LoRA: model đích tự trả lời khi được đọc tài liệu, chỉ bỏ câu bị cắt cụt hoặc có logit không hợp lệ. Không lọc theo đáp án mẫu.

```bash
python -m scripts.vi_meta.vietdoc build    # CPU: cắt đoạn, loại trùng, chia train/validation
python -m scripts.vi_meta.vietdoc ask      # Gemma 4 12B QAT Q4_0 qua llama-server: câu hỏi
python -m scripts.vi_meta.vietdoc answer   # Linux/WSL + vLLM: Qwen3-4B, target top-16
python -m scripts.vi_meta.vietdoc package  # CPU: vietdoc_v1.tar kèm SHA-256
```

Cần đặt `PYTHONPATH=src`. Mỗi bước tự chạy tiếp từ cache. Kết quả ở `data/raw_datasets/vi_meta/vietdoc_v1/` và `data/raw_datasets/self_gen/Qwen/Qwen3-4B-Instruct-2507/vi_meta_vietdoc_v1/`, đều ngoài Git.

Kết quả thực tế (30/12/2026):

| | Việt | Anh |
|---|---:|---:|
| Câu hỏi sinh ra | 21.595 train, 482 validation | 2.413 train, 484 validation |
| Câu trả lời được giữ (train) | 21.205 | 2.405 |
| Câu trả lời được giữ (validation) | 470 | 484 |
| Bị loại vì trả lời bị cắt | 390 | 8 |

Tổng: 23.610 mẫu train và 954 mẫu validation. Đoạn văn validation: 100 mỗi ngôn ngữ.

- Tiếng Anh chỉ chiếm khoảng 10% để model đỡ quên.
- Loại văn bản có chung ít nhất 45 từ liên tiếp với validation/test của VietDoc, EnDoc, ViQuAD, hoặc với 200 văn bản mỗi ngôn ngữ dành cho `scripts/gate_week5.py`.
- Khoảng 11% đoạn tiếng Việt dài hơn một chunk 512 token. Trainer còn cắt ngẫu nhiên đoạn ngắn thành nhiều chunk.
- Khoảng một nửa số câu hỏi yêu cầu trả lời ngắn.

Mẫu được trợ lý AI đọc duyệt theo ủy quyền của tác giả, không phải kiểm định độc lập của con người. Trang VietDoc chưa khai báo giấy phép.

## Điều cần nhớ

- **Khối `system` rỗng:** checkpoint gốc chỉ có nó ở ngữ cảnh, không có ở câu hỏi. `scripts/vi_meta/distill.py` thêm vào cả hai, nên target v4 lệch với lúc đánh giá.
- **Không train trên Windows:** backward của bản `flash_attn` cục bộ trả gradient NaN dù loss bình thường. `FiniteGuard` dừng train khi loss hoặc `grad_norm` không hữu hạn.
- **Hệ số LoRA:** mã nhân thẳng `lora_alpha = 45,25`, không chia cho `r`.
- **Prompt đánh giá:** Qwen3-4B trả lời dài nên Token F1 thấp. Bài báo báo ROUGE-L recall cho model này; nên báo cả hai.

## Mốc trước khi train

60 văn bản VietDoc-Small (split train, khoảng 3.500 token), base và encoder NF4:

| Cách làm | Token F1 | ROUGE-L recall |
|---|---:|---:|
| D2L cả văn bản, chunk 512 | 2,2% | 8,2% |
| D2L cả văn bản, một chunk | 11,7% | 26,9% |
| D2L nén đoạn liên quan nhất | 17,9% | 46,3% |
| D2L nén 3 đoạn liên quan nhất | 12,4% | 31,6% |
| RAG, 3 đoạn | 34,6% | 83,9% |

## Kết quả train (31/12/2026)

366 bước (6 epoch) trên một A100-SXM4 80 GB, 1 giờ 40 phút, VRAM đỉnh ở bước thử 77,5 GB. Mã: `531f441`.

| Bước | Loss validation Việt | Loss validation Anh |
|---|---:|---:|
| 50 | 0,539 | 0,467 |
| **100** | **0,512** | 0,470 |
| 150 | 0,518 | 0,487 |
| 200 | 0,526 | 0,498 |
| 250 | 0,534 | 0,513 |
| 300 | 0,547 | 0,527 |
| 350 | 0,555 | 0,537 |

Loss train giảm đến khoảng 0,18, còn loss validation tiếng Việt tăng sau bước 100: model học vẹt. Lượt sau nên dừng ở khoảng 2 epoch hoặc thêm văn bản. Chọn **bước 100**.

Cùng 60 văn bản và cùng đoạn truy hồi với mốc trước khi train. Mỗi ô là Token F1 / ROUGE-L recall:

| Cách làm | Gốc | Bước 100 | Bước 300 | Chênh F1 bước 100 − gốc (CI 95%) |
|---|---:|---:|---:|---:|
| D2L cả văn bản, chunk 512 | 2,2% / 8,2% | 9,9% / 20,3% | 9,5% / 25,8% | +7,8 (5,1; 10,8) |
| D2L cả văn bản, một chunk | 11,6% / 26,9% | 14,5% / 28,8% | 13,6% / 25,9% | +2,8 (−0,4; 7,2) |
| D2L nén đoạn liên quan nhất | 17,9% / 46,3% | 25,1% / 51,4% | 22,8% / 54,5% | +7,2 (2,9; 12,2) |
| D2L nén 3 đoạn liên quan nhất | 12,4% / 31,5% | 18,1% / 36,8% | 15,1% / 35,2% | +5,8 (2,3; 9,9) |
| RAG, 3 đoạn (không dùng D2L) | 34,6% / 83,9% | 34,6% / 83,8% | 34,6% / 83,8% | 0 |

- Chênh lệch giữa bước 100 và 300 chưa có ý nghĩa thống kê ở cách làm nào.
- Mốc gốc chạy trên RTX 3060, hai checkpoint mới chạy trên A100. RAG gần như không đổi nên khác biệt phần cứng không đáng kể.
- Đây là tập phát triển (split train của VietDoc-Small, đã loại khỏi dữ liệu train), không phải điểm benchmark.
- Checkpoint: `namviet157/vietdoc-d2l-qwen3-4b` (riêng tư), bản cục bộ ở `train_outputs/vietdoc_v1/`. SHA-256 bước 100: `494d722a…f8f61a`.

## Mở rộng dữ liệu (`vietdoc_v2`, đang sinh)

Lượt v1 học vẹt sau khoảng 1,6 epoch và nguồn VietDoc đã dùng hết, nên v2 lấy văn bản mới bằng `scripts/vi_meta/web.py`.

| Tập | Đoạn văn | Token | Từ 1.000 token trở lên |
|---|---:|---:|---:|
| Train: Wikipedia 6.400, trang cơ quan/tổ chức 3.200, báo và web 6.400, EnDoc 1.046 | 17.046 | 15,0 triệu | 6.791 |
| Validation tiếng Việt | 150 | 132 nghìn | 59 |
| Kho ShiftProbe (`probe_pool.jsonl`) | 2.000 | 1,7 triệu | 789 |

- Mỗi bài chỉ góp một đoạn. Cả bài bị loại nếu có chung 25 từ liên tiếp với tập đánh giá, 18.699 trang Enterprise, đoạn văn v1 hoặc bài đã lấy. Vì vậy ba tập trên tách nhau theo tài liệu gốc.
- **Không dùng kho ShiftProbe để train D2L.** Probe cần adapter của tài liệu mà hypernetwork chưa thấy.
- Câu hỏi: 5 câu cho đoạn ngắn, 6 câu cho đoạn dài, ít nhất hai câu về số liệu, ngày tháng hoặc tên riêng.
- Nguồn web lọc tự động (FineWeb-2, ODC-By; Wikipedia, CC BY-SA 3.0). Vẫn còn một ít trang quảng cáo, chưa kiểm duyệt từng trang.

`vietdoc_v3` lấy toàn bộ trang FineWeb-2 đạt bộ lọc mà v2 chưa dùng, chỉ trong shard `000_00000`: 28.822 đoạn, 14,7 triệu token, 4.026 đoạn từ 1.000 token. Cùng quy tắc loại trùng, kể cả với kho ShiftProbe. Chạy sau khi v2 xong câu hỏi và câu trả lời.

```bash
python -m scripts.vi_meta.web --run vietdoc_v2
python -m scripts.vi_meta.web --run vietdoc_v3 --rest-of vietdoc_v2
GEMMA_SLOTS=6 python -m scripts.vi_meta.vietdoc ask --run vietdoc_v2
```

## Sinh dữ liệu trên máy Khoa (Slurm)

`scripts/run_slurm_data.sh` chạy câu hỏi và câu trả lời trên một A100 40 GB của `gpu03`. Chép `inputs.tar` (từ dataset `vietdoc-d2l-vi-v2`) vào `vietdoc/data`, rồi gửi job từ login node, trong `vietdoc/src`:

```bash
bash scripts/run_slurm_data.sh pilot vietdoc_v2   # cài đặt, 100 đoạn mới, 1.024 câu trả lời
bash scripts/run_slurm_data.sh full vietdoc_v2    # chạy hết; gửi lại lệnh này nếu job hết giờ
```

- Cuối log `vietdoc_pilot-*.out` có thời gian ước tính và 20 mẫu để đọc duyệt. Chỉ chạy `full` sau khi duyệt.
- Không chạy model trên login node và không đăng nhập Hugging Face ở đó, vì đây là tài khoản dùng chung.
## Train trên Vast.ai

Cấu hình: `configs/qwen_4b_d2l_vietdoc.yaml`, cho một GPU 80 GB. Máy cần Ubuntu, driver hỗ trợ CUDA 12.4 trở lên, ổ đĩa ít nhất 80 GB (lượt 31/12 dùng khoảng 53 GB; đặt `D2L_MIN_DISK_GIB=30` khi chạy lại trên máy đã tải model). Không cần token Hugging Face.

```bash
# Trên máy thuê
git clone -b vn https://github.com/VietDocMemory/doc-to-lora.git && cd doc-to-lora

# Trên máy cục bộ (PORT và HOST lấy từ nút SSH của Vast.ai)
scp -P PORT data/raw_datasets/vi_meta/vietdoc_v1/vietdoc_v1.tar root@HOST:~/doc-to-lora/

# Trên máy thuê
tar xf vietdoc_v1.tar
bash scripts/run_vastai.sh --stage vietdoc --smoke-only   # 20 bước + validation nhỏ
bash scripts/run_vastai.sh --stage vietdoc                # chạy lại 20 bước rồi train chính trong tmux
```

- Log và VRAM ở `train_outputs/vast/`, checkpoint ở `train_outputs/runs/`. Trainer chỉ giữ 2 checkpoint mới nhất, nên phải tự giữ riêng trọng số của các mốc trước (ví dụ bằng hardlink) nếu muốn chọn theo validation.
- Nếu hết VRAM: giảm `max_packed_inp_len` và `max_qas_len` xuống 1024, rồi `max_packed_ctx_len` xuống 3072.
- Chép `pytorch_model.bin` của checkpoint tốt nhất về trước khi xóa máy thuê.

Đánh giá trên máy cục bộ, cùng 60 văn bản:

```bash
python -m scripts.gate_week5 --n 60 --langs vi --checkpoint train_outputs/vietdoc_v1/checkpoint-100/pytorch_model.bin --tag _vietdoc100
```
