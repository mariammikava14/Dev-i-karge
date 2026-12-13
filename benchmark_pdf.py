import argparse
import os
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from sentence_transformers import SentenceTransformer

DEFAULT_FILE = (
    "2. Ethics in Information Technology -- George Walter Reynolds -- 6th Edition, 2019.pdf"
)
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass
class Chunk:
    location: str
    index: int
    text: str


def configure_utf8_stdout() -> None:
    """Prevent UnicodeEncodeError when printing Georgian/Unicode text on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def get_peak_ram_mb() -> float | None:
    """Cross-platform peak process RAM (RSS / Working Set) in MB."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return counters.PeakWorkingSetSize / (1024 * 1024)
        except Exception:
            return None
        return None

    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports in kilobytes
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    except Exception:
        return None


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def extract_pdf_pages(pdf_path: Path) -> tuple[list[str], str]:
    """Extract PDF pages using pypdf, PyMuPDF (fitz), or system pdftotext."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return [(page.extract_text() or "") for page in reader.pages], "pypdf"
    except ImportError:
        pass

    try:
        import fitz  # PyMuPDF

        with fitz.open(str(pdf_path)) as doc:
            return [page.get_text("text") for page in doc], "pymupdf"
    except ImportError:
        pass

    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        result = subprocess.run(
            [pdftotext_bin, str(pdf_path), "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        pages = result.stdout.split("\x0c")
        if pages and not pages[-1].strip():
            pages.pop()
        return pages, "pdftotext"

    raise RuntimeError(
        "No PDF reader found. Install pypdf with: pip install pypdf"
    )


def extract_docx_paragraphs(docx_path: Path) -> list[str]:
    with zipfile.ZipFile(docx_path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    paragraphs: list[str] = []
    for para in root.iter(WORD_NS + "p"):
        text = "".join(node.text or "" for node in para.iter(WORD_NS + "t")).strip()
        if text:
            paragraphs.append(text)
    return paragraphs


def chunk_pdf_pages(
    pages: list[str],
    chunk_words: int,
    overlap_words: int,
    min_words: int = 10,
) -> tuple[list[Chunk], int]:
    step = max(1, chunk_words - overlap_words)
    chunks: list[Chunk] = []
    total_words = 0

    for page_num, page_text in enumerate(pages, start=1):
        words = page_text.split()
        total_words += len(words)
        if len(words) < min_words:
            continue

        if len(words) <= chunk_words:
            chunks.append(
                Chunk(location=f"p.{page_num}", index=len(chunks), text=" ".join(words))
            )
            continue

        for start in range(0, len(words), step):
            slice_words = words[start : start + chunk_words]
            if len(slice_words) < min_words and start > 0:
                break
            chunks.append(
                Chunk(
                    location=f"p.{page_num}",
                    index=len(chunks),
                    text=" ".join(slice_words),
                )
            )
            if start + chunk_words >= len(words):
                break

    return chunks, total_words


def chunk_paragraphs(
    paragraphs: list[str],
    chunk_words: int,
    overlap_words: int,
) -> tuple[list[Chunk], int]:
    chunks: list[Chunk] = []
    total_words = sum(len(p.split()) for p in paragraphs)

    current: list[str] = []
    current_words = 0
    start_para = 1

    for idx, para in enumerate(paragraphs, start=1):
        p_words = len(para.split())
        if current and current_words + p_words > chunk_words:
            chunks.append(
                Chunk(
                    location=f"¶{start_para}-{idx - 1}",
                    index=len(chunks),
                    text="\n".join(current),
                )
            )
            kept: list[str] = []
            kept_words = 0
            for prev in reversed(current):
                w = len(prev.split())
                if kept and kept_words + w > overlap_words:
                    break
                kept.append(prev)
                kept_words += w
            current = list(reversed(kept))
            current_words = kept_words
            start_para = idx - len(current)

        current.append(para)
        current_words += p_words

    if current:
        chunks.append(
            Chunk(
                location=f"¶{start_para}-{len(paragraphs)}",
                index=len(chunks),
                text="\n".join(current),
            )
        )

    return chunks, total_words


def main() -> None:
    configure_utf8_stdout()

    parser = argparse.ArgumentParser(
        description="Cross-platform PDF/DOCX/TXT vectorization benchmark (CPU/CUDA/MPS)."
    )
    parser.add_argument("file", nargs="?", default=DEFAULT_FILE, help="Path to PDF/DOCX/TXT file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="SentenceTransformer model")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--fp16", action="store_true", help="Use float16 on CUDA/MPS for faster GPU inference")
    parser.add_argument("--chunk-words", type=int, default=250)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (0 = PyTorch default)")
    parser.add_argument("--max-chunks", type=int, default=0, help="0 = all chunks")
    parser.add_argument("--query", default="What is whistleblowing in IT?")
    args = parser.parse_args()

    file_path = Path(args.file)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    device = select_device(args.device)
    cpu_count = os.cpu_count() or 1
    if device == "cpu" and args.threads > 0:
        torch.set_num_threads(min(args.threads, cpu_count))

    ext = file_path.suffix.lower()
    size_kb = file_path.stat().st_size / 1024
    size_str = f"{size_kb / 1024:.2f} MB" if size_kb >= 1024 else f"{size_kb:.1f} KB"

    print(f"OS / CPU:   {platform.system()} ({platform.machine()}) | {cpu_count} logical cores")
    print(f"File:       {file_path.name} ({size_str})")
    print(f"Model:      {args.model}")
    if device.startswith("cuda") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Device:     {device} ({gpu_name}, {vram_gb:.1f} GB VRAM, fp16={args.fp16})")
    else:
        cuda_note = (
            ""
            if torch.version.cuda
            else " [CPU-only PyTorch build]"
        )
        print(f"Device:     {device} (torch threads={torch.get_num_threads()}){cuda_note}")
    print(f"Batch size: {args.batch_size} | Chunk: {args.chunk_words}w (overlap {args.overlap_words}w)\n")

    t0 = perf_counter()
    if ext == ".pdf":
        units, extractor = extract_pdf_pages(file_path)
        unit_label = f"pages ({extractor})"
    elif ext == ".docx":
        units = extract_docx_paragraphs(file_path)
        unit_label = "paragraphs (docx)"
    else:
        units = [
            p.strip()
            for p in file_path.read_text(encoding="utf-8").split("\n\n")
            if p.strip()
        ]
        unit_label = "paragraphs (text)"
    t_extract = perf_counter() - t0

    t0 = perf_counter()
    if ext == ".pdf":
        chunks, total_words = chunk_pdf_pages(units, args.chunk_words, args.overlap_words)
    else:
        chunks, total_words = chunk_paragraphs(units, args.chunk_words, args.overlap_words)
    if args.max_chunks > 0:
        chunks = chunks[: args.max_chunks]
    t_chunk = perf_counter() - t0

    if not chunks:
        raise ValueError("No text chunks were extracted from the file.")

    print(f"[1/4] Extracted {len(units)} {unit_label} ({total_words:,} words) in {t_extract:.3f}s")
    print(f"[2/4] Built {len(chunks):,} chunks in {t_chunk:.4f}s")

    t0 = perf_counter()
    model = SentenceTransformer(args.model, device=device)
    if args.fp16 and device in ("cuda", "mps"):
        model.half()
    t_load = perf_counter() - t0
    print(f"[3/4] Loaded model in {t_load:.2f}s")

    if device.startswith("cuda") and torch.cuda.is_available():
        model.encode("query: warmup", show_progress_bar=False, convert_to_tensor=True)
        sync_device(device)
        torch.cuda.reset_peak_memory_stats()

    passages = [f"passage: {c.text}" for c in chunks]
    sync_device(device)
    t0 = perf_counter()
    embeddings = model.encode(
        passages,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_tensor=True,
    )
    sync_device(device)
    t_encode = perf_counter() - t0

    peak_ram_mb = get_peak_ram_mb()
    chunks_per_sec = len(chunks) / t_encode if t_encode > 0 else 0.0
    ms_per_chunk = (t_encode / len(chunks)) * 1000 if chunks else 0.0

    print(f"[4/4] Encoded {len(chunks):,} chunks ({tuple(embeddings.shape)}) in {t_encode:.3f}s")
    print("\n--- Benchmark Summary ---")
    print(f"Vectorization time: {t_encode:.3f}s")
    print(f"Speed:              {chunks_per_sec:.2f} chunks/s | {ms_per_chunk:.1f} ms/chunk")
    if peak_ram_mb is not None:
        print(f"Peak RAM (RSS):     {peak_ram_mb:.0f} MB")
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"Peak GPU VRAM:      {peak_vram_mb:.0f} MB")

    sync_device(device)
    t0 = perf_counter()
    q_emb = model.encode(f"query: {args.query}", convert_to_tensor=True)
    scores = model.similarity(q_emb, embeddings)[0]
    top_vals, top_idxs = torch.topk(scores, k=min(3, len(chunks)))
    sync_device(device)
    t_search_ms = (perf_counter() - t0) * 1000

    print(f'\n--- Test Search: "{args.query}" ({t_search_ms:.1f} ms) ---')
    for score, idx in zip(top_vals.tolist(), top_idxs.tolist()):
        chunk = chunks[idx]
        snippet = chunk.text[:180].replace("\n", " | ")
        print(f"[{score:.4f}] {chunk.location} | {snippet}...")


if __name__ == "__main__":
    main()
