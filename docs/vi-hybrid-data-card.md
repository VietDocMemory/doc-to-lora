## Dữ liệu cho bộ nhớ hybrid trên tài liệu dài

Ba cấu hình dưới đây là **chỉ mục dữ liệu**: mỗi dòng có `source_repo`, `source_revision` và `example_id` để lấy nội dung ở bản nguồn đã chốt. Các bản Parquet này không sao chép văn bản, câu hỏi hoặc đáp án nguồn.

| Cấu hình | Nguồn | Quy mô | Mục đích |
| --- | --- | ---: | --- |
| `ViProbe` | [UIT‑ViQuAD 2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0) + [VIMQA](https://huggingface.co/datasets/nguyenlab/vimqa) | 23.103 train / 4.647 validation | Huấn luyện và chọn ngưỡng cho probe đo độ đủ bằng chứng. Có câu có/không có đáp án và cặp đa đoạn đủ/thiếu một đoạn hỗ trợ. |
| `ViLongSingleHop` | [VN Enterprise RAG Bench 300](https://huggingface.co/datasets/daudaudinang/vn-enterprise-rag-bench300) | 200 test | 123 câu `needle` và 77 câu `single`, mỗi câu có một trang bằng chứng dạng văn bản trong tài liệu từ 32 trang. |
| `ViLongMultiHop` | Cùng Enterprise RAG Bench | 174 test | Câu `multi_hop` có bằng chứng văn bản ở ít nhất hai tài liệu khác nhau, trong đó có một tài liệu từ 32 trang. |

Enterprise gồm tài liệu doanh nghiệp giả lập hoặc được biên soạn từ nguồn mở. Hai cấu hình Enterprise chọn các mẫu đã đạt kiểm tra trả lời từ văn bản ở nguồn; chúng là pilot tiếng Việt theo miền doanh nghiệp. Theo yêu cầu tác giả, giữ toàn bộ QA Enterprise ngoài huấn luyện, kể cả huấn luyện probe. Chọn ngưỡng trên `ViProbe/validation` trước khi chạy Enterprise.

### Probe nằm ở đâu trong pipeline?

Probe đọc **câu hỏi và các đoạn RAG vừa truy xuất** để chấm độ đủ bằng chứng. Nếu điểm thấp, hệ thống có thể truy xuất thêm rồi chấm lại. Nếu bằng chứng vẫn thiếu, hệ thống từ chối. Probe dùng trạng thái ẩn của mô hình đóng băng; tri thức tài liệu vẫn nằm trong các đoạn truy xuất.

Khi bằng chứng đủ, nhánh **Direct** tạo câu trả lời từ tri thức sẵn có trong trọng số mô hình; nhánh **RAG** tạo câu trả lời có ngữ cảnh truy xuất. **TrustMargin** xếp hạng hai câu trả lời đã sinh. Câu trả lời cuối cùng vẫn cần được đối chiếu với nguồn.

### Huấn luyện trên đoạn ngắn, đánh giá trên tài liệu dài

Dùng `ViProbe/train` để huấn luyện probe và `ViProbe/validation` để chọn ngưỡng. Sau khi khóa ngưỡng, đánh giá trên hai tập Enterprise với cùng câu hỏi ở hai chế độ: **đoạn bằng chứng chuẩn** (oracle) và **đoạn top‑K do RAG truy xuất**. So sánh hai chế độ giúp tách ảnh hưởng của truy xuất khỏi khả năng nhận biết đủ bằng chứng. Tài liệu nguồn có thể dài hàng trăm trang dù đầu vào của probe chỉ là các đoạn top‑K.

Hai tập test hiện chọn câu **có đáp án trong corpus**. Các nhóm `unanswerable` (thiếu thông tin trong kho) và `prior_trap` (tri thức sẵn có xung đột với tài liệu) phù hợp cho đánh giá riêng về từ chối và chọn nguồn; hiện chưa có trong VietDoc. Các nhóm `version`, `false_premise` và `synthesis` cũng chưa được đưa vào hai tập này.

### Cách lấy nội dung gốc

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download

probe = load_dataset("namviet157/VietDoc", "ViProbe", split="validation")
single = load_dataset("namviet157/VietDoc", "ViLongSingleHop", split="test")
multi = load_dataset("namviet157/VietDoc", "ViLongMultiHop", split="test")

item = single[0]
questions = hf_hub_download(
    item["source_repo"], "questions/questions.jsonl",
    repo_type="dataset", revision=item["source_revision"],
)
pages = hf_hub_download(
    item["source_repo"], "pages.jsonl",
    repo_type="dataset", revision=item["source_revision"],
)
```

- **Probe:** tải `data/<source_split>-00000-of-00001.parquet` ở bản nguồn đã chốt và nối `example_id` với `id`. Với ViQuAD dùng `context` gốc. Với VIMQA, lấy `context.title` và `context.sentences` tại các vị trí trong `passage_indices`, tính từ 0. Các biến thể cùng ID nằm cùng split. Tiêu đề ViQuAD và tiêu đề bằng chứng VIMQA thuộc validation được giữ riêng; các đoạn nhiễu validation trùng với tài liệu train được loại.
- **Enterprise:** nối `example_id` với `qid` trong `questions/questions.jsonl`. Dùng `pages.jsonl` để lập chỉ mục tài liệu theo (`doc_id`, `page`). `document_ids` và `evidence` là **nhãn chấm**; chỉ dùng để chọn tài liệu cho đối chứng oracle hoặc tính điểm. Khi đo RAG và truy xuất thích nghi, chạy retrieval trên corpus, không đưa sẵn các ID vàng vào truy vấn.

### Hai nhãn của probe

`context_sufficient` cho biết ngữ cảnh được cấp có đủ căn cứ trả lời hay không. `corpus_answerable` có thể là `null`: một câu ViQuAD không trả lời được từ đoạn đã cho chưa chứng minh toàn bộ corpus cũng không có đáp án. Với cặp VIMQA, nhãn ở cấp corpus giữ nguyên khi bỏ một đoạn hỗ trợ. Mẫu `missing_support` là mẫu âm tạo theo quy tắc loại bằng chứng; có kiểm tra đáp án nguyên văn không còn trong các đoạn giữ lại, nhưng vẫn có thể cần kiểm tra thủ công khi làm bộ đánh giá cuối.

Điều khoản áp dụng theo các nguồn gốc. VIMQA ghi CC BY-NC-SA 4.0; Enterprise ghi CC BY-SA 4.0 và ghi nguồn từng tài liệu trong `manifest.jsonl`. Cấu hình đối chứng ViHERMES cũ của Doc-to-LoRA không được dùng làm test độc lập cho mô hình đã train trên `ViSingleMultiHop`.
