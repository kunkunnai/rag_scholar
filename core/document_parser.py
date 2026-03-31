import base64
import glob
import io
import logging
import os
import re
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Optional

from PIL import Image
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_PARSE_LOCKS: Dict[str, threading.Lock] = {}
_PARSE_LOCKS_GUARD = threading.Lock()


def _get_parse_lock(key: str) -> threading.Lock:
    with _PARSE_LOCKS_GUARD:
        if key not in _PARSE_LOCKS:
            _PARSE_LOCKS[key] = threading.Lock()
        return _PARSE_LOCKS[key]


def encode_image(image_path: str, max_size: int = 1024):
    """Resize/compress image and return base64 string."""
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            width, height = img.size
            if width > max_size or height > max_size:
                ratio = min(max_size / width, max_size / height)
                new_size = (int(width * ratio), int(height * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)

            buffered = io.BytesIO()
            img.save(buffered, format="JPEG", quality=85)
            return base64.b64encode(buffered.getvalue()).decode("utf-8")
    except Exception as exc:
        logger.error("[Image Error] preprocessing failed: %s", exc)
        return None


class RAGFlowPaperParser:
    def __init__(self, progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None):
        headers_to_split_on = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
        self.md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
        self.output_root = os.path.join(project_root, "mineru_output")
        self.max_concurrent_mineru = max(int(os.getenv("RAG_MAX_CONCURRENT_MINERU", "1")), 1)
        self.mineru_timeout_seconds = max(int(os.getenv("MINERU_TIMEOUT_SECONDS", "1800")), 1)
        self._mineru_semaphore = threading.Semaphore(self.max_concurrent_mineru)
        self.progress_callback = progress_callback
        # VLM should stay enabled by default; control with env if needed.
        self.enable_vlm_enrich = os.getenv("RAG_ENABLE_VLM_ENRICH", "1").strip().lower() in {"1", "true", "yes"}
        self.vlm_max_images = max(int(os.getenv("RAG_VLM_MAX_IMAGES", "64")), 0)
        self.vlm_timeout_seconds = max(int(os.getenv("RAG_VLM_TIMEOUT_SECONDS", "40")), 5)

    def _emit_progress(
        self,
        stage: str,
        current: Optional[int] = None,
        total: Optional[int] = None,
        message: str = "",
    ):
        if not self.progress_callback:
            return
        payload: Dict[str, Any] = {"stage": stage, "message": message}
        if current is not None:
            payload["current"] = current
        if total is not None:
            payload["total"] = total
        try:
            self.progress_callback(payload)
        except Exception:
            pass

    def parse_pdf(self, pdf_path: str, paper_id: str) -> List[Document]:
        """Parse PDF with MinerU, split markdown and enrich image/table chunks via VLM."""
        abs_pdf_path = os.path.abspath(pdf_path)
        if not os.path.exists(abs_pdf_path):
            raise FileNotFoundError(f"PDF not found: {abs_pdf_path}")

        base_name = os.path.splitext(os.path.basename(abs_pdf_path))[0]
        parse_lock = _get_parse_lock(base_name.lower())

        with parse_lock:
            os.makedirs(self.output_root, exist_ok=True)
            paper_output_dir = os.path.join(self.output_root, base_name)
            magic_pdf_exe = os.path.join(sys.prefix, "Scripts", "magic-pdf.exe")

            md_files = []
            if os.path.exists(paper_output_dir):
                md_files = glob.glob(os.path.join(paper_output_dir, "**", "*.md"), recursive=True)
            main_md_files = [f for f in md_files if not f.endswith(("_layout.md", "_middle.md"))]

            if not main_md_files:
                logger.info("[MinerU] parsing %s", base_name)
                self._emit_progress("mineru", message=f"正在解析 PDF：{base_name}")
                if not os.path.exists(magic_pdf_exe):
                    raise RuntimeError(f"magic-pdf.exe not found: {magic_pdf_exe}")

                cmd = [magic_pdf_exe, "-p", abs_pdf_path, "-o", self.output_root, "-m", "auto"]
                with self._mineru_semaphore:
                    try:
                        completed = subprocess.run(
                            cmd,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=self.mineru_timeout_seconds,
                        )
                    except subprocess.TimeoutExpired as exc:
                        raise RuntimeError(f"MinerU timeout after {self.mineru_timeout_seconds}s") from exc

                if completed.returncode != 0:
                    logger.error("[MinerU Error] stderr:\n%s", completed.stderr)
                    raise RuntimeError("MinerU parse process failed")

                md_files = glob.glob(os.path.join(paper_output_dir, "**", "*.md"), recursive=True)
                main_md_files = [f for f in md_files if not f.endswith(("_layout.md", "_middle.md"))]

                if not main_md_files:
                    raise RuntimeError("MinerU completed but no markdown output found")

            logger.info("[Parser] splitting markdown chunks")
            self._emit_progress("split", message="正在切分文档内容")
            target_md_file = sorted(main_md_files)[0]
            with open(target_md_file, "r", encoding="utf-8") as f:
                full_markdown_text = f.read()

            final_chunks: List[Document] = []
            chunk_idx = 0
            for doc in self.md_splitter.split_text(full_markdown_text):
                for chunk in self.text_splitter.split_documents([doc]):
                    meta = {"paper_id": paper_id, "chunk_index": chunk_idx}
                    meta.update(chunk.metadata)
                    chunk.metadata = meta
                    final_chunks.append(chunk)
                    chunk_idx += 1
            self._emit_progress("split_done", current=chunk_idx, total=chunk_idx, message=f"切分完成，共 {chunk_idx} 个片段")

            logger.info("[VLM] processing image/table markdown blocks")
            return self._process_docs_with_vlm(final_chunks, paper_output_dir)

    def _process_docs_with_vlm(self, docs: List[Document], search_root: str) -> List[Document]:
        """Convert image references in chunks into markdown table/text through VLM."""
        if not self.enable_vlm_enrich:
            logger.info("[VLM] skipped (RAG_ENABLE_VLM_ENRICH=0)")
            self._emit_progress("vlm_skipped", message="已跳过图片理解")
            return docs

        if self.vlm_max_images <= 0:
            logger.info("[VLM] skipped (RAG_VLM_MAX_IMAGES=0)")
            self._emit_progress("vlm_skipped", message="图片理解上限为0，已跳过")
            return docs

        image_index: Dict[str, str] = {}
        for root, _, files in os.walk(search_root):
            for name in files:
                lower = name.lower()
                if lower.endswith((".jpg", ".jpeg", ".png")) and name not in image_index:
                    image_index[name] = os.path.join(root, name)

        if not image_index:
            return docs

        vlm = ChatOpenAI(
            model="Qwen/Qwen2-VL-72B-Instruct",
            max_tokens=2048,
            temperature=0.1,
            timeout=self.vlm_timeout_seconds,
        )
        image_pattern = re.compile(r"!\[.*?\]\((.*?\.(?:jpg|png|jpeg))\)", re.IGNORECASE)
        image_parse_cache: Dict[str, str] = {}
        parsed_count = 0
        referenced = set()
        for doc in docs:
            for m in image_pattern.finditer(doc.page_content):
                referenced.add(os.path.basename(m.group(1)))
        total_target = min(len(referenced), self.vlm_max_images)
        self._emit_progress("vlm", current=0, total=max(total_target, 1), message=f"开始图片理解，最多处理 {total_target} 张")
        vlm_unavailable = False

        for doc in docs:
            if vlm_unavailable:
                break
            content = doc.page_content
            matches = list(image_pattern.finditer(content))
            if not matches:
                continue

            for match in matches:
                if vlm_unavailable:
                    break
                full_img_tag = match.group(0)
                img_path_in_md = match.group(1)
                basename = os.path.basename(img_path_in_md)
                real_path = image_index.get(basename)
                if not real_path:
                    continue

                if basename in image_parse_cache:
                    md_table = image_parse_cache[basename]
                    doc.page_content = doc.page_content.replace(
                        full_img_tag,
                        f"\n[Vision Parsing Result]:\n{md_table}\n",
                    )
                    continue

                if parsed_count >= self.vlm_max_images:
                    continue

                b64_data = encode_image(real_path)
                if not b64_data:
                    continue

                prompt = (
                    "You are an academic data structuring assistant. "
                    "Analyze the table/figure and output markdown only. "
                    "Do not include explanations."
                )
                msg = HumanMessage(
                    content=[
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_data}"}},
                    ]
                )

                try:
                    res = vlm.invoke([msg])
                    md_table = res.content.strip()
                    image_parse_cache[basename] = md_table
                    parsed_count += 1
                    self._emit_progress(
                        "vlm",
                        current=parsed_count,
                        total=max(total_target, parsed_count, 1),
                        message=f"图片理解中：{parsed_count}/{max(total_target, parsed_count)}",
                    )
                    doc.page_content = doc.page_content.replace(
                        full_img_tag,
                        f"\n[Vision Parsing Result]:\n{md_table}\n",
                    )
                except Exception as exc:
                    logger.error("[VLM Error] image conversion failed: %s", exc)
                    msg = str(exc).lower()
                    if "insufficient" in msg or "balance" in msg or "30001" in msg or "403" in msg:
                        vlm_unavailable = True
                        self._emit_progress(
                            "vlm_skipped",
                            current=parsed_count,
                            total=max(total_target, parsed_count, 1),
                            message="VLM 服务余额不足，已跳过后续图片理解",
                        )

        logger.info("[VLM] finished: parsed=%s cached_unique=%s", parsed_count, len(image_parse_cache))
        self._emit_progress(
            "vlm_done",
            current=parsed_count,
            total=max(total_target, parsed_count, 1),
            message=f"图片理解完成：{parsed_count} 张",
        )
        return docs
