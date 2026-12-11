"""Translate all 1,600 official Loong samples with a local Hy-MT3 model."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

if __package__:
    from .vi_pipeline import ROOT, load_env, publish_dataset_files
else:
    from vi_pipeline import ROOT, load_env, publish_dataset_files


REVISION = "6d2115b8b48a3d19412ccb52a0c9c4ee37869af4"
METADATA = f"https://raw.githubusercontent.com/MozerWang/Loong/{REVISION}/data/loong.jsonl"
ARCHIVE = "https://alibaba-research.oss-cn-beijing.aliyuncs.com/loong/doc.zip"
ARCHIVE_SHA256 = "ceb75be50f7f114f231e3a8069b51457745ea7db151c017f00de33d0789ab4cc"
TASKS = {1: "Spotlight Locating", 2: "Comparison", 3: "Clustering", 4: "Chain of Reasoning"}
MODELS = {"tencent/Hy-MT3-7B": 7, "tencent/Hy-MT3-30B-A3B": 30}
WINDOW = 8192
GEN_LIMIT = 4096
FIXED_BLOCK = re.compile(
    r"^[ \t]*(?:```|~~~)[^\n]*\n.*?^[ \t]*(?:```|~~~)[ \t]*(?:\n|$)"
    r"|\\begin\{(?P<env>(?:table|tabular|tabularx|tabulary|longtable|array|align|aligned|alignat|"
    r"alignedat|flalign|equation|gather|gathered|multline|split|cases|dcases|rcases|"
    r"[pbBvV]?matrix|smallmatrix)\*?)\}"
    r".*?\\end\{(?P=env)\}"
    r"|<table\b[^>]*>.*?</table>"
    r"|^[^\n]*\|[^\n]*\n[ \t]*\|?[ \t]*:?-{3,}[ :|\t-]*\|[ :|\t-]*(?:\n|$)"
    r"(?:^[^\n]*\|[^\n]*(?:\n|$))*",
    re.M | re.S | re.I,
)
INLINE = re.compile(
    r"\$\$[\s\S]+?\$\$|(?<!\\)\$[^$\n]+?\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\]"
    r"|`[^`\n]+`|https?://[^\s)>]+|\{(?:docs|instruction|question)\}"
    r"|(?<!\w)[A-Z][a-z][\w-]*(?:[ \t]+[A-Z][a-z][\w-]*)+(?!\w)"
    r"|(?<!\w)[A-Z]{2,}[A-Z0-9]*(?!\w)"
)
PARAGRAPH_BREAK = re.compile(r"(\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*)")
SENTENCE_BREAK = re.compile(r"(?<=[。！？；])|(?<=[.!?;])\s+|\n")
WORDS = re.compile(r"[a-z]+[\w-]*|\d+(?:[.,]\d+)*|[\u3400-\u9fff]+", re.I)
STOP_WORDS = {"the", "and", "for", "from", "with", "that", "this", "was", "were", "are",
              "what", "which", "who", "when", "where", "how"}


def blocks(text):
    start = 0
    for match in FIXED_BLOCK.finditer(text):
        if match.start() > start:
            yield False, text[start:match.start()]
        yield True, match[0]
        start = match.end()
    if start < len(text):
        yield False, text[start:]


def word_count(text):
    return sum(len(word) if "\u3400" <= word[0] <= "\u9fff" else 1 for word in WORDS.findall(text))


def halves(text):
    middle = len(text) // 2
    for pattern in (PARAGRAPH_BREAK, SENTENCE_BREAK, re.compile(r"\s+")):
        boundaries = [m for m in pattern.finditer(text) if len(text) // 4 < m.start() < 3 * len(text) // 4]
        if boundaries:
            split = min(boundaries, key=lambda m: abs(m.start() - middle))
            return text[:split.start()], split[0], text[split.end():]
    return text[:middle], "", text[middle:]


def two_sentences(text):
    sentences = [sentence.strip() for sentence in SENTENCE_BREAK.split(text) if sentence.strip()]
    return " ".join(sentences[-2:])


def mask_inline(text, pattern=INLINE):
    values = {}
    serial = 0

    def mask(match):
        nonlocal serial
        key = f"ZXQ{serial:04d}QXZ"
        while key in text:
            serial += 1
            key = f"ZXQ{serial:04d}QXZ"
        serial += 1
        values[key] = match[0]
        return key

    return pattern.sub(mask, text), values


class RetryChunk(Exception):
    pass


def local_json(url, payload=None, timeout=10):
    if payload is not None:
        url = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(url, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def gguf_server(executable, model_path, cache_dir):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log_path = cache_dir / "llama-server.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen([
            executable, "--model", model_path, "--host", "127.0.0.1", "--port", str(port),
            "--ctx-size", str(WINDOW), "--n-gpu-layers", "auto", "--parallel", "1",
        ], stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 180
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if local_json(f"{url}/health", timeout=2).get("status") == "ok":
                        break
                except (TimeoutError, URLError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"llama-server did not load Hy-MT3 GGUF; see {log_path}")
            yield f"{url}/completion"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class Translator:
    def __init__(self, model_id, snapshot, backend, free_gib, document_cache, gguf_url=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.engine = None
        self.gguf_url = gguf_url
        self.document_cache = document_cache
        document_cache.mkdir(parents=True, exist_ok=True)
        if gguf_url:
            return
        quantized = free_gib < MODELS[model_id] * 2 + 3
        if backend == "vllm" and quantized:
            raise ValueError("This GPU requires bitsandbytes 4-bit; select --backend auto or transformers")
        if backend != "transformers" and not quantized:
            try:
                os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
                from vllm import LLM, SamplingParams

                self.sampling_params = SamplingParams
                self.engine = LLM(model=snapshot, dtype="bfloat16", max_model_len=WINDOW)
            except (ImportError, RuntimeError, ValueError, OSError) as exc:
                if backend == "vllm":
                    raise
                print(f"vLLM unavailable ({type(exc).__name__}); using Transformers", file=sys.stderr)
        if self.engine is None:
            options = {"device_map": {"": torch.cuda.current_device()}}
            if quantized:
                print(f"Free VRAM: {free_gib:.1f} GiB. Loading NF4 via bitsandbytes.")
                # Fused Hy-V3 expert tensors are not nn.Linear, so they are not
                # covered by the default bitsandbytes replacement.
                offload = MODELS[model_id] == 30
                if offload:
                    import psutil

                    cpu_gib = psutil.virtual_memory().available // (1024 ** 3) - 4
                    if cpu_gib < 64:
                        raise RuntimeError(
                            "Hy-MT3-30B NF4 leaves fused experts unquantized. Use a recent CUDA "
                            "llama-server for the official Q4_K_M model, or at least 64 GiB of free host RAM."
                        )
                    options.update(device_map="auto", max_memory={
                        torch.cuda.current_device(): f"{int(free_gib) - 3}GiB", "cpu": f"{cpu_gib}GiB",
                    })
                options["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                    llm_int8_enable_fp32_cpu_offload=offload,
                )
            self.model = AutoModelForCausalLM.from_pretrained(
                snapshot, dtype=torch.bfloat16,
                local_files_only=True, **options,
            ).eval()

    def generate(self, source, reference, language):
        lang = {"en": "English", "zh": "Chinese"}[language]
        if len(reference) > 2048:
            ref_ids = self.tokenizer.encode(reference, add_special_tokens=False)
            if len(ref_ids) > 2048:
                reference = self.tokenizer.decode(ref_ids[-2048:], skip_special_tokens=True)
        prompt = (
            f"Translate the {lang} source into Vietnamese. Output only the translation of SOURCE. "
            "Do not translate the reference or repeat it. Keep international proper names, identifiers, "
            "numbers, Markdown structure and every ZXQ...QXZ placeholder unchanged.\n"
            f"REFERENCE (context only):\n{reference}\n\nSOURCE:\n{source}"
        )
        messages = [{"role": "user", "content": prompt}]
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        if len(ids) > WINDOW - GEN_LIMIT:
            raise RetryChunk("prompt exceeds the token budget")
        limit = min(GEN_LIMIT, WINDOW - len(ids))
        if self.gguf_url:
            reply = local_json(self.gguf_url, {
                "prompt": ids, "n_predict": limit, "temperature": 0, "cache_prompt": True,
            }, timeout=600)
            if reply.get("stopped_limit") or reply.get("stop_type") == "limit":
                raise RetryChunk("llama-server reached the output limit")
            return reply["content"].strip()
        if self.engine is not None:
            output = self.engine.generate(
                [{"prompt_token_ids": ids}], self.sampling_params(temperature=0, max_tokens=limit),
                use_tqdm=False,
            )[0].outputs[0]
            if output.finish_reason == "length":
                raise RetryChunk("vLLM reached the output limit")
            return output.text.strip()
        import torch

        with torch.inference_mode():
            inputs = torch.tensor([ids], device=self.model.device)
            output = self.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=limit, do_sample=False, temperature=None, top_p=None, top_k=None,
            )[0][len(ids):]
        if len(output) >= limit:
            raise RetryChunk("Transformers reached the output limit")
        return self.tokenizer.decode(output, skip_special_tokens=True).strip()

    def piece(self, text, reference, language):
        if not text.strip():
            return text
        left = len(text) - len(text.lstrip())
        end = len(text.rstrip())
        core = text[left:end]
        masked, values = mask_inline(core)
        if masked in values:
            return text
        try:
            if word_count(core) > 1800:
                raise RetryChunk("source exceeds the word budget")
            result = self.generate(masked, reference, language)
            if not result or any(result.count(key) != 1 for key in values):
                raise RetryChunk("empty translation or a changed protected placeholder")
            for key, original in values.items():
                result = result.replace(key, original)
        except RetryChunk as exc:
            if len(core) < 32:
                raise RuntimeError(f"Cannot translate a short chunk: {exc}") from exc
            a, sep, b = halves(core)
            # An inline formula or protected name must not be cut in two.
            if any(m.start() < len(a) < m.end() for m in INLINE.finditer(core)):
                parts = list(INLINE.finditer(core))
                split = min({m.start() for m in parts} | {m.end() for m in parts},
                            key=lambda idx: (idx in (0, len(core)), abs(idx - len(a))))
                if split in (0, len(core)):
                    raise RuntimeError("Cannot split an oversized protected span") from exc
                a, sep, b = core[:split], "", core[split:]
            result = self.piece(a, reference, language) + sep + self.piece(b, two_sentences(a), language)
        return text[:left] + result + text[end:]

    def translate(self, text, language):
        result = []
        reference = ""
        for fixed, body in blocks(text):
            if fixed:
                result.append(body)
                continue
            paragraphs = PARAGRAPH_BREAK.split(body)
            pending = ""
            for idx in range(0, len(paragraphs), 2):
                paragraph = paragraphs[idx]
                separator = paragraphs[idx + 1] if idx + 1 < len(paragraphs) else ""
                if pending and word_count(pending + paragraph) > 1800:
                    result.append(self.piece(pending, reference, language))
                    reference = two_sentences(pending)
                    pending = ""
                pending += paragraph + separator
            result.append(self.piece(pending, reference, language))
            if pending.strip():
                reference = two_sentences(pending)
        return "".join(result)

    def translate_document(self, text, language):
        key = sha256(f"{language}\n{text}".encode()).hexdigest()
        path = self.document_cache / f"{key}.txt"
        if path.is_file():
            return path.read_text(encoding="utf-8")
        translated = self.translate(text, language)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(translated.encode("utf-8"))
        Path(temp.name).replace(path)
        return translated


def download(url, target):
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temp = Path(output.name)
        try:
            with urlopen(url, timeout=60) as incoming:
                shutil.copyfileobj(incoming, output)
        except BaseException:
            output.close()
            temp.unlink()
            raise
    temp.replace(target)
    return target


class SourceDocuments:
    def __init__(self, archive):
        self.archive = archive
        self.paths = {}
        for entry in archive.infolist():
            name = entry.filename
            # The official archive stores UTF-8 Chinese names without the ZIP UTF-8 flag.
            if not entry.flag_bits & 0x800:
                name = name.encode("cp437").decode("utf-8")
            path = PurePosixPath(name)
            if len(path.parts) >= 3 and path.parts[:1] == ("doc",) and not path.name.startswith("."):
                domain = path.parts[1]
                relative = "/".join(path.parts[2:])
                self.paths[domain, relative] = entry.filename
        self.legal = json.loads(self.read("legal", "legal.json"))

    @lru_cache(maxsize=256)
    def read(self, domain, filename):
        return self.archive.read(self.paths[domain, filename]).decode("utf-8-sig")

    def documents(self, item):
        domain = item["type"]
        for index, name in enumerate(item["doc"], start=1):
            if domain == "paper":
                text = self.read(domain, name)
                text = text.split("\n", 1)[0].strip("# ").strip() + "\n" + text
            elif domain == "legal":
                case = self.legal[name]
                hide_result = item["level"] == 4 and "阅读以上判决文书，我将给你若干份判决结果：" in item["instruction"]
                text = f"《判决文书{index}》\n" + case["content"] + ("" if hide_result else case["result"])
            elif domain == "financial":
                needle = str(name) if item["level"] == 4 else f"2024-{name}"
                needle = needle.replace("\\", "/")
                files = [file for d, file in self.paths if d == domain and file.endswith(".txt")]
                exact = [file for file in files if file.endswith(f"{needle}.txt")
                         or file in {f"{needle}-j.txt", f"{needle}-n.txt"}]
                # Some metadata uses the company name up to the first hyphen.
                abbreviated = [file for file in files if file.startswith(needle + "-")]
                matches = exact or abbreviated or [file for file in files if needle in file]
                if not matches:
                    raise ValueError(f"Missing Loong financial document for {name}")
                # The official loader takes the first match; use archive order.
                filename = matches[0]
                text = f"《{PurePosixPath(filename).stem.split('-')[-1]}》\n" + self.read(domain, filename)
            else:
                raise ValueError(f"Unknown Loong domain {domain}")
            yield str(name), text


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)


def lexemes(text):
    terms = set()
    for word in WORDS.findall(text.lower()):
        if "\u3400" <= word[0] <= "\u9fff":
            terms.update(word[i:i+2] for i in range(len(word) - 1))
        elif (len(word) > 2 or word[0].isdigit()) and word not in STOP_WORDS:
            terms.add(word)
    return terms


def infer_evidence(item, documents):
    """Rank verbatim source spans by answer and question overlap; no generated citations."""
    question = lexemes(item["question"])
    answer = lexemes(" ".join(strings(item["answer"])))
    candidates = []
    for doc_id, text in documents:
        start = 0
        for boundary in SENTENCE_BREAK.finditer(text + "\n"):
            end = boundary.start()
            segment = text[start:end]
            span_start = start
            start = boundary.end()
            terms = lexemes(segment)
            answer_hits, question_hits = terms & answer, terms & question
            if not answer_hits:
                continue
            score = (2 * len(answer_hits) + len(question_hits)) / max(1, len(terms) ** 0.5)
            candidates.append((score, doc_id, span_start, end, segment))
    result = []
    per_doc = Counter()
    for score, doc_id, start, end, text in sorted(candidates, reverse=True):
        if per_doc[doc_id] < 2:
            result.append(dict(document_id=doc_id, start=start, end=end, text=text, score=score))
            per_doc[doc_id] += 1
        if len(result) == 12:
            break
    return result


def read_progress(path, run):
    completed = set()
    if not path.exists():
        return completed
    with path.open("r+b") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(start)
                break
            row = json.loads(line)
            if row["run"] != run or row["id"] in completed:
                raise ValueError(f"Incompatible or duplicate row in {path}: {row['id']}")
            completed.add(row["id"])
    return completed


@contextmanager
def journal_lock(path):
    # Advisory OS lock releases automatically even if the translation is killed.
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def translate_value(value, translate):
    if isinstance(value, str):
        return translate(value)
    if isinstance(value, list):
        return [translate_value(child, translate) for child in value]
    if isinstance(value, dict):
        return {key: translate_value(child, translate) for key, child in value.items()}
    return value


def translate_sample(item, source, engine, run):
    language = item["language"]
    translate = lambda text: engine.translate(text, language)
    documents = list(source.documents(item))
    translated_docs = [
        {"id": doc_id, "text": engine.translate_document(text, language)} for doc_id, text in documents
    ]
    template = translate(item["prompt_template"])
    if any(template.count(key) != item["prompt_template"].count(key)
           for key in ("{docs}", "{instruction}", "{question}")):
        raise ValueError(f"Loong template placeholders changed: {item['id']}")
    return dict(
        id=item["id"], run=run, source_lang=language, task_type=TASKS[item["level"]],
        length_level=item["set"], source_length=item["length"], domain=item["type"],
        question=translate(item["question"]), source_question=item["question"],
        answer=translate_value(item["answer"], translate), source_answer=item["answer"],
        instruction=translate(item["instruction"]), prompt_template=template,
        documents=translated_docs, shuffle_doc=item["shuffle_doc"],
        inferred_evidence=infer_evidence(item, documents),
    )


def export(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([
        ("id", pa.string()), ("run", pa.string()), ("source_lang", pa.string()),
        ("task_type", pa.string()), ("length_level", pa.int64()), ("source_length", pa.int64()),
        ("domain", pa.string()), ("question", pa.string()), ("source_question", pa.string()),
        ("answer", pa.string()), ("source_answer", pa.string()), ("instruction", pa.string()),
        ("prompt_template", pa.string()), ("shuffle_doc", pa.bool_()),
        ("documents", pa.list_(pa.struct([("id", pa.string()), ("text", pa.string())]))),
        ("inferred_evidence", pa.list_(pa.struct([
            ("document_id", pa.string()), ("start", pa.int64()), ("end", pa.int64()),
            ("text", pa.string()), ("score", pa.float64()),
        ]))),
    ])
    output = path.with_suffix(".parquet")
    with path.open(encoding="utf-8") as stream, pq.ParquetWriter(output, schema) as writer:
        batch = []
        for line in stream:
            row = json.loads(line)
            for key in ("answer", "source_answer"):
                row[key] = json.dumps(row[key], ensure_ascii=False)
            batch.append(row)
            if len(batch) == 8:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    publish_dataset_files({"vi_data/vi_loong/test/data.parquet": output}, "Publish complete Vietnamese Loong")


def setup_environment():
    env = ROOT / ".venv-translate"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(["uv", "venv", "--allow-existing", "--python", "3.12", str(env)], check=True)
    backend = os.getenv("UV_TORCH_BACKEND") or ("auto" if shutil.which("nvidia-smi") else "cpu")
    packages = ["torch", "transformers>=5.6,<6", "accelerate", "huggingface-hub", "python-dotenv", "pyarrow"]
    if backend != "cpu":
        packages.append("bitsandbytes")
    subprocess.run(["uv", "pip", "install", "--python", str(python), f"--torch-backend={backend}",
                    *packages], check=True)
    print(f"Run translation with {python} {Path(__file__)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="tencent/Hy-MT3-7B")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--backend", choices=("auto", "vllm", "transformers"), default="auto")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "raw_data/loong")
    parser.add_argument("--output", type=Path, default=ROOT / "raw_data/loong/vi_loong.jsonl")
    parser.add_argument("--offline", action="store_true", help="Use cached source files and model only; imply no upload.")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--setup", action="store_true", help="Create the isolated uv translation environment and exit.")
    args = parser.parse_args()
    if args.setup:
        setup_environment()
        return
    if args.output.suffix.lower() != ".jsonl":
        parser.error("--output must be a .jsonl progress file")

    from huggingface_hub import hf_hub_download, snapshot_download

    load_env()
    metadata = args.cache_dir / f"{REVISION}-loong.jsonl"
    archive = args.cache_dir / "doc.zip"
    if args.offline:
        if not metadata.is_file() or not archive.is_file():
            raise FileNotFoundError("Official Loong metadata and documents must be cached before offline use")
    else:
        download(METADATA, metadata)
        download(ARCHIVE, archive)
    if sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"Loong document archive checksum mismatch: {archive}")
    items = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines()]
    expected = {row["id"] for row in items}
    if len(items) != len(expected) or len(expected) != 1600 or {
        row["language"] for row in items
    } != {"en", "zh"} or {row["set"] for row in items} != {1, 2, 3, 4} or {
        row["level"] for row in items
    } != set(TASKS):
        raise ValueError("Official Loong coverage check failed")
    snapshot = snapshot_download(
        args.model, revision=args.model_revision, local_files_only=args.offline,
        allow_patterns=["*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken"],
    )
    run = sha256(f"vi-loong-v1:{REVISION}:{args.model}:{Path(snapshot).name}".encode()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(journal_lock(args.output.with_suffix(".lock")))
        zip_file = stack.enter_context(ZipFile(archive))
        completed = read_progress(args.output, run)
        if completed - expected:
            raise ValueError("JSONL contains unknown Loong IDs")
        if completed != expected:
            import torch

            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("Hy-MT3 requires a CUDA GPU with bfloat16 support for this pipeline")
            free = torch.cuda.mem_get_info()[0] / (1024 ** 3)
            if free < 6:
                raise RuntimeError(f"Only {free:.1f} GiB of CUDA VRAM is available for Hy-MT3")
            if args.backend == "vllm" and free < MODELS[args.model] * 2 + 3:
                raise RuntimeError("There is insufficient free VRAM for BF16 vLLM; use --backend auto")
            source = SourceDocuments(zip_file)
            gguf_url = None
            executable = shutil.which("llama-server") if args.backend == "auto" else None
            if MODELS[args.model] == 30 and free < 63 and executable:
                gguf = hf_hub_download(
                    "tencent/Hy-MT3-30B-A3B-GGUF", "Hy-MT3-30B-A3B-Q4_K_M.gguf",
                    local_files_only=args.offline,
                )
                gguf_url = stack.enter_context(gguf_server(executable, gguf, args.cache_dir))
            else:
                snapshot = snapshot_download(
                    args.model, revision=Path(snapshot).name, local_files_only=args.offline,
                    allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt", "*.tiktoken"],
                )
            engine = Translator(args.model, snapshot, args.backend, free,
                                args.cache_dir / "translated-documents" / run, gguf_url)
            with args.output.open("a", encoding="utf-8", newline="\n") as journal:
                for item in items:
                    if item["id"] in completed:
                        continue
                    row = translate_sample(item, source, engine, run)
                    journal.write(json.dumps(row, ensure_ascii=False) + "\n")
                    journal.flush()
                    os.fsync(journal.fileno())
                    completed.add(row["id"])
                    print(f"{len(completed)}/{len(expected)} {row['id']}", flush=True)
        if not (args.no_upload or args.offline):
            export(args.output)


if __name__ == "__main__":
    main()
