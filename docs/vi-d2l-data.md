# Dữ liệu D2L tiếng Việt (`vietdoc_v1`)

Cập nhật 29/12/2026. Hướng hiện tại: train tiếp checkpoint `qwen_4b_d2l` của SakanaAI trên tiếng Việt.

## Quy trình

Làm theo bài báo Doc-to-LoRA: model đích tự trả lời khi được đọc tài liệu, chỉ bỏ câu bị cắt cụt hoặc có logit không hợp lệ. Không lọc theo đáp án mẫu.

```bash
python -m scripts.vi_meta.vietdoc build    # CPU: cắt đoạn, loại trùng, chia train/validation
python -m scripts.vi_meta.vietdoc ask      # Gemma 4 12B QAT Q4_0 qua llama-server: câu hỏi
python -m scripts.vi_meta.vietdoc answer   # Linux/WSL + vLLM: Qwen3-4B, target top-16
```

Cần đặt `PYTHONPATH=src`. Mỗi bước tự chạy tiếp từ cache. Kết quả ở `data/raw_datasets/vi_meta/vietdoc_v1/` và `data/raw_datasets/self_gen/Qwen/Qwen3-4B-Instruct-2507/vi_meta_vietdoc_v1/`, đều ngoài Git.

| | Việt | Anh |
|---|---:|---:|
| Đoạn train | 4.503 | 500 |
| Đoạn validation | 100 | 100 |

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

| Cách làm | Token F1 |
|---|---:|
| D2L cả văn bản, chunk 512 | 2,2% |
| D2L cả văn bản, một chunk | 11,7% |
| D2L nén đoạn liên quan nhất | 17,9% |
| D2L nén 3 đoạn liên quan nhất | 12,4% |
| RAG, 3 đoạn | 34,6% |
