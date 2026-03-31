import glob
import json
import os
import re
import sys
import tempfile
import threading
import urllib.request
import uuid
import warnings
from urllib.parse import urlparse

from mcp.server.fastmcp import FastMCP

from core.agent_graph import ScholarAgent
from core.arxiv_searcher import ArxivSearcher
from core.document_parser import RAGFlowPaperParser
from core.hybrid_retriever import HybridRetrieverEngine

WORKING_DIR = os.path.abspath(os.getenv("RAG_WORKING_DIR", r"D:\rag-agent"))
os.makedirs(WORKING_DIR, exist_ok=True)
os.chdir(WORKING_DIR)

lock_file = os.path.join(WORKING_DIR, "qdrant_db", ".lock")
if os.path.exists(lock_file):
    try:
        os.remove(lock_file)
    except Exception:
        pass

try:
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr:
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

warnings.filterwarnings("ignore")

_real_stdout = sys.stdout
sys.stdout = sys.stderr

parser = RAGFlowPaperParser()
retriever = HybridRetrieverEngine()
scholar_agent = ScholarAgent(retriever)
arxiv_searcher = ArxivSearcher()
mcp = FastMCP("Scholar_RAG_Server")

CATALOG_FILE = os.path.join(WORKING_DIR, "paper_catalog.json")
CATALOG_LOCK = threading.RLock()
INGEST_SEMAPHORE = threading.Semaphore(max(int(os.getenv("RAG_MAX_CONCURRENT_INGEST", "1")), 1))


def _load_catalog_unlocked():
    if not os.path.exists(CATALOG_FILE):
        return {}
    try:
        with open(CATALOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _atomic_write_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", dir=os.path.dirname(path) or ".") as f:
            json.dump(payload, f, ensure_ascii=False, indent=4)
            f.flush()
            os.fsync(f.fileno())
            tmp_path = f.name
        os.replace(tmp_path, path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_catalog():
    with CATALOG_LOCK:
        return _load_catalog_unlocked()


def save_catalog(paper_id: str, filename: str):
    with CATALOG_LOCK:
        cat = _load_catalog_unlocked()
        cat[paper_id] = filename
        _atomic_write_json(CATALOG_FILE, cat)


def _build_paper_id(pdf_path: str) -> str:
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    base_name = re.sub(r"[^0-9A-Za-z_\-]", "_", base_name)
    with CATALOG_LOCK:
        catalog = _load_catalog_unlocked()
        i = 1
        while True:
            candidate = f"{base_name}_{i:04d}"
            if candidate not in catalog:
                return candidate
            i += 1


@mcp.tool(name="download_and_ingest_paper")
def download_and_ingest_paper(pdf_url: str) -> str:
    """Download paper from URL and ingest into local knowledge base."""
    try:
        download_dir = os.path.join(WORKING_DIR, "downloaded_papers")
        os.makedirs(download_dir, exist_ok=True)

        parsed_url = urlparse(pdf_url)
        base_name = os.path.basename(parsed_url.path) or "paper.pdf"
        if not base_name.lower().endswith(".pdf"):
            base_name += ".pdf"

        stem, ext = os.path.splitext(base_name)
        safe_stem = re.sub(r"[^0-9A-Za-z_\-]", "_", stem)
        local_pdf_path = os.path.join(download_dir, f"{safe_stem}_{uuid.uuid4().hex[:8]}{ext}")

        req = urllib.request.Request(pdf_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60.0) as response, open(local_pdf_path, "wb") as out_file:
            out_file.write(response.read())

        return parse_local_paper(local_pdf_path)

    except Exception as exc:
        return f"[Error] download failed: {exc}"


@mcp.tool()
def search_arxiv_papers(query: str, max_results: int = 5) -> str:
    """Search papers from Arxiv platform."""
    return arxiv_searcher.search_papers(query, max_results)


@mcp.tool()
def parse_local_paper(pdf_path: str, paper_id: str = "") -> str:
    """Parse local PDF and ingest into local knowledge base."""
    try:
        if not os.path.exists(pdf_path):
            return f"[Error] local pdf not found: {pdf_path}"

        if not paper_id:
            paper_id = _build_paper_id(pdf_path)

        with INGEST_SEMAPHORE:
            chunks = parser.parse_pdf(pdf_path, paper_id)
            retriever.ingest_documents(chunks)
            save_catalog(paper_id, os.path.basename(pdf_path))

        return (
            f"[Status] ingest completed. "
            f"paper_id={paper_id}, chunks={len(chunks)}"
        )

    except RuntimeWarning as warn:
        if str(warn) == "MINERU_RUNNING_IN_BACKGROUND":
            return (
                "[Status] MinerU process started in background.\n"
                "Please monitor parsing progress in the console window.\n"
                "Run ingest command again after parsing finishes."
            )
        return f"[Warning] {warn}"
    except Exception as exc:
        return f"[Error] ingest failed: {exc}"


@mcp.tool()
def search_knowledge_base(query: str, paper_id: str = "") -> str:
    """Semantic retrieval from local knowledge base."""
    try:
        pid_filter = paper_id if paper_id else None
        result = scholar_agent.ask(query, paper_id=pid_filter)
        return str(result)
    except Exception as exc:
        return f"[Error] query failed: {exc}"


@mcp.tool()
def list_parsed_papers() -> str:
    """List parsed/ingested papers in local catalog."""
    cat = load_catalog()
    if not cat:
        return "[Status] knowledge base is empty."
    lines = [f"- [{k}] {v}" for k, v in cat.items()]
    return "[Database Catalog]\n" + "\n".join(lines)


if __name__ == "__main__":
    sys.stdout = _real_stdout
    mcp.run()
