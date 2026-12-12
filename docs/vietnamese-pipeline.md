# Pipeline Doc-to-LoRA tiếng Việt

Điền `.env` theo [`.env.example`](../.env.example). Cần token Hugging Face loại **Write** và quyền đọc `ura-hcmut/ViHERMES`. Script Vast.ai dùng trực tiếp thông tin xác thực trong môi trường. Script kiểm tra credentials in **public key** để dán vào **Vast.ai → Keys**.

## Tiền xử lý và đẩy lên Hub

Các lệnh sau chạy độc lập với môi trường huấn luyện, kể cả khi máy chuẩn bị dữ liệu không có GPU:

```bash
PYTHONPATH=src uv run --no-project --python 3.11 \
  --with 'transformers==4.51.3' --with pyarrow --with jinja2 --with python-dotenv \
  python -m scripts.prepare_vi_datasets --mode all

uv run --no-project --with huggingface-hub --with python-dotenv \
  python scripts/check_local_credentials.py
```

Trên PowerShell, đặt `$env:PYTHONPATH='src'` trước lệnh `uv run` và bỏ dấu `\` nối dòng. Dùng `--mode ViQuAD2.0` hoặc `--mode ViSingleMultiHop` để chạy riêng; `viquad_only` và `full` vẫn dùng được làm tham số cũ. Dùng `--no-upload` để chỉ xuất Parquet. Có thể đặt bản QA ViHERMES (`.jsonl`, `.json`, `.csv` hoặc `.parquet`) trong `raw_data/vi_hermes`, kèm corpus riêng nếu QA không có `context_block`.

Trên Hub, `ViQuAD2.0` và `ViSingleMultiHop` lần lượt trỏ tới Parquet hiện có trong `vi_data/viquad_only/` và `vi_data/full/`. `ViQuAD2.0/test` giữ nguyên câu hỏi nguồn với `responses: []` vì bộ công bố không có nhãn test. ViHERMES chia gần 85/15 theo **số nhóm tài liệu liên thông**; tỷ lệ số QA có thể khác. ViHERMES và VIMQA có điều khoản sử dụng phi thương mại; ViHERMES yêu cầu trích dẫn bài ACIIDS 2026.

### ViSingleHop

Tập riêng này gộp ViQuAD 2.0 với các QA single-hop đã xác nhận của [UIT‑ViNewsQA](https://arxiv.org/abs/2006.11138). ViNewsQA cũng có câu cần kết hợp nhiều câu văn, nên chỉ có span đáp án trích xuất chưa đủ để xác nhận là single-hop.

Đặt bản ViNewsQA chính thức dạng SQuAD JSON (`train.json` và `dev.json` hoặc `validation.json`) trong `raw_data/vi_newsqa/`. Trong cùng thư mục, đặt `single_hop_ids.json` chứa ID QA đã xác nhận theo split, ví dụ cấu trúc `{"train": ["<ID QA train>"], "validation": ["<ID QA validation>"]}`. Có thể chỉ định đường dẫn khác bằng `--vinewsqa-dir` và `--vinewsqa-review`.

Dùng `--mode ViSingleHop` với lệnh tiền xử lý ở trên. Tập này có `train` và `validation` riêng. `--mode all` tiếp tục chuẩn bị hai tập huấn luyện gốc; chạy `ViSingleHop` riêng khi đã có ViNewsQA và danh sách ID.

## Dịch Loong trên GPU local

```bash
python scripts/translate_vi_loong.py --setup
.venv-translate/bin/python scripts/translate_vi_loong.py
# Hoặc dùng model 30B:
.venv-translate/bin/python scripts/translate_vi_loong.py \
  --model tencent/Hy-MT3-30B-A3B --output raw_data/loong/vi_loong_30b.jsonl
```

Trên Windows dùng `.\.venv-translate\Scripts\python.exe`. Cùng lệnh và cùng đường dẫn JSONL sẽ tiếp tục từ mẫu cuối đã ghi. Dùng `--offline` sau khi tài liệu và model đã có trong cache nếu không cần kết nối hoặc upload. `inferred_evidence` chứa các đoạn gốc được xếp hạng theo độ khớp với QA, kèm ID tài liệu và vị trí ký tự trong tài liệu nguồn đã dựng; đây là bằng chứng suy ra, không phải nhãn gold.

Ở chế độ `auto`, script chọn vLLM nếu đã được cài trong `.venv-translate` và đủ VRAM, hoặc dùng Transformers, với NF4 khi thiếu VRAM. Với 30B trên GPU 24 GB, dùng một bản `llama-server` có CUDA và hỗ trợ `HYV3` trên `PATH` để script tự chọn GGUF Q4_K_M chính thức. Transformers/BitsAndBytes không tự lượng tử hóa các tensor expert hợp nhất, nên đường dự phòng Transformers của 30B cần thêm RAM host để offload.

## Vast.ai

Trên máy Ubuntu CUDA 12.4 có repo và `.env`, đặt `HF_DATASET_REPO=VietDoc` nếu dùng `namviet157/VietDoc`. Script tải được dữ liệu từ repo public hoặc private mà tài khoản có quyền đọc:

```bash
# Chỉ kiểm tra 20 bước, không mở phiên train chính:
bash scripts/run_vastai.sh --stage pilot --smoke-only

bash scripts/run_vastai.sh --stage pilot
# Sau khi pilot kết thúc:
bash scripts/run_vastai.sh --stage full
```

Script ghi log và mức dùng VRAM của smoke-test 20 step vào `train_outputs/vast/`. Nếu smoke-test đạt, script mở phiên `tmux` và in lệnh attach. Checkpoint đầy đủ được đẩy mỗi 1.000 step vào `pilot/checkpoint-*` hoặc `full/checkpoint-*` trong cùng model repo; hai giai đoạn đều khởi tạo từ checkpoint Sakana.

## Benchmark phân cấp

Trên CPU, có thể cân bằng lại VietDoc Small/Medium từ bản xuất hiện có, giữ nguyên Tiny, Enterprise Stress và các split tiếng Anh:

```bash
uv run --no-project --with datasets --with python-dotenv --with transformers --with jinja2 \
  python -m scripts.build_tiered_datasets --rebalance-vi
python -m scripts.eval_tiered_baselines --dry-run
```

`data/tiered_benchmarks/report.json` ghi số QA theo split và nguồn. Trình đánh giá đối chiếu SHA-256 của từng JSONL với `data/tiered_benchmarks/eval_inputs.json` trước khi dùng dữ liệu. Dry-run dùng dự đoán giả lập và không đo latency; báo cáo nằm dưới `eval_results/tiered_eval/dry_run/`.

Trên Vast.ai, dùng môi trường Linux CUDA của dự án có PyTorch BF16, FlashAttention 2 và `HF_TOKEN`. Chép các JSONL `test` gốc của `vietdoc_tiny`, `vietdoc_enterprise_stress`, `endoc_tiny`, `vietdoc_small` và `endoc_small` lên máy thuê dưới cùng thư mục `master_jsonl`; Parquet trên Hub không mang theo biên chunk hoặc cờ `has_prior_trap`. Nếu dùng gói `vast-benchmark-inputs.tar.gz` đã tạo, giải nén gói ở thư mục muốn lưu `master_jsonl`.

```bash
bash scripts/run_vastai_benchmark.sh --input /path/to/master_jsonl
```

Thêm `--limit 2` để chạy smoke-test GPU riêng. Trình chạy tự tải Qwen, pilot 3000 và hai mô hình BGE vào Hugging Face cache; mặc định đánh giá cả năm tập theo thứ tự nêu trên.
