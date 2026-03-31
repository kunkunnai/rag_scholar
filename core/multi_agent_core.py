import glob
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import warnings
from typing import Any, Dict, Optional, Sequence, TypedDict, Annotated
import operator

import httpx
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from core.agent_graph import ScholarAgent
from core.arxiv_searcher import ArxivSearcher
from core.document_parser import RAGFlowPaperParser
from core.hybrid_retriever import HybridRetrieverEngine


try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    task_payload: Dict[str, Any]


class ScholarWorkflow:
    _CN_NUM_MAP = {
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
        "十": 10,
    }

    def __init__(self):
        print("[System] Initializing workflow engine...")
        self.llm_supervisor = ChatOpenAI(
            model="Qwen/Qwen2.5-7B-Instruct",
            temperature=0.1,
        )
        self.enable_supervisor_llm = os.getenv("RAG_ENABLE_SUPERVISOR_LLM", "0").strip().lower() in {"1", "true", "yes"}

        self._progress_lock = threading.RLock()
        self._runtime_progress: Dict[str, Any] = {
            "stage": "idle",
            "message": "",
            "current": 0,
            "total": 1,
            "ratio": 0.0,
            "updated_at": time.time(),
        }

        self.hybrid_engine = HybridRetrieverEngine()
        self.scholar_agent = ScholarAgent(self.hybrid_engine)
        self.parser = RAGFlowPaperParser(progress_callback=self._on_parser_progress)
        self.searcher = ArxivSearcher()

    def reset_runtime_progress(self):
        with self._progress_lock:
            self._runtime_progress = {
                "stage": "idle",
                "message": "",
                "current": 0,
                "total": 1,
                "ratio": 0.0,
                "updated_at": time.time(),
            }

    def get_runtime_progress(self) -> Dict[str, Any]:
        with self._progress_lock:
            return dict(self._runtime_progress)

    def _set_progress(
        self,
        stage: str,
        message: str = "",
        current: Optional[int] = None,
        total: Optional[int] = None,
    ):
        with self._progress_lock:
            self._runtime_progress["stage"] = stage
            self._runtime_progress["message"] = message
            if current is not None:
                self._runtime_progress["current"] = current
            if total is not None:
                self._runtime_progress["total"] = max(int(total), 1)
            c = float(self._runtime_progress.get("current", 0))
            t = float(max(self._runtime_progress.get("total", 1), 1))
            self._runtime_progress["ratio"] = max(0.0, min(c / t, 1.0))
            self._runtime_progress["updated_at"] = time.time()

    def _on_parser_progress(self, payload: Dict[str, Any]):
        stage = str(payload.get("stage", "parser"))
        message = str(payload.get("message", ""))
        current = payload.get("current")
        total = payload.get("total")
        self._set_progress(stage=stage, message=message, current=current, total=total)

    @staticmethod
    def _extract_json_text(raw_text: str) -> str:
        text = (raw_text or "").strip()
        if text.startswith("```json"):
            return text[7:-3].strip()
        if text.startswith("```"):
            return text[3:-3].strip()

        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            return match.group(0)
        return text

    @staticmethod
    def _sanitize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        safe = payload if isinstance(payload, dict) else {}

        urls = safe.get("urls", [])
        paths = safe.get("paths", [])
        if isinstance(urls, str):
            urls = [urls]
        if isinstance(paths, str):
            paths = [paths]

        count = safe.get("count", 3)
        try:
            count = int(count)
        except Exception:
            count = 3
        count = min(max(count, 1), 15)

        mode = str(safe.get("mode", "")).strip() or ""
        source_url = str(safe.get("source_url", "")).strip()

        return {
            "query": str(safe.get("query", "")).strip(),
            "count": count,
            "urls": [u for u in urls if isinstance(u, str) and u.strip()],
            "paths": [p for p in paths if isinstance(p, str) and p.strip()],
            "mode": mode,
            "source_url": source_url,
        }

    @staticmethod
    def _worker_messages_after_last_user(messages: Sequence[BaseMessage]):
        last_user_idx = -1
        for i, msg in enumerate(messages):
            if isinstance(msg, HumanMessage):
                last_user_idx = i

        workers = []
        for i, msg in enumerate(messages):
            if i <= last_user_idx:
                continue
            if isinstance(msg, AIMessage) and getattr(msg, "name", "") in {"Searcher", "Ingester", "Reader"}:
                workers.append(msg)
        return workers

    @classmethod
    def _extract_requested_count(cls, text: str) -> Optional[int]:
        if not text:
            return None

        t = str(text).strip().lower()
        if not t:
            return None

        m = re.search(r"(\d+)\s*(?:篇|个|paper|papers|article|articles)", t, re.IGNORECASE)
        if m:
            return int(m.group(1))

        m = re.search(r"(一|二|两|三|四|五|六|七|八|九|十)\s*(?:篇|个)", t)
        if m:
            return cls._CN_NUM_MAP.get(m.group(1))

        for cn, num in cls._CN_NUM_MAP.items():
            if f"{cn}篇" in t:
                return num

        if re.search(r"\bone\s+(?:paper|article)\b", t):
            return 1
        if re.search(r"\btwo\s+(?:papers|articles)\b", t):
            return 2
        if re.search(r"\bthree\s+(?:papers|articles)\b", t):
            return 3
        return None

    @staticmethod
    def _extract_urls(text: str) -> list[str]:
        if not text:
            return []
        urls = re.findall(r"https?://[^\s\]）)>,，。]+", text)
        cleaned = []
        for u in urls:
            uu = u.strip().rstrip(".。,，)")
            if uu not in cleaned:
                cleaned.append(uu)
        return cleaned

    @staticmethod
    def _extract_paths(text: str) -> list[str]:
        if not text:
            return []
        paths = re.findall(r"[A-Za-z]:\\[^\s\"'<>|?*]+\.pdf", text)
        uniq = []
        for p in paths:
            if p not in uniq:
                uniq.append(p)
        return uniq

    @staticmethod
    def _is_summary_request(text: str) -> bool:
        if not text:
            return False
        t = str(text).lower()
        keywords = [
            "\u8bb2\u5565",
            "\u8bb2\u4ec0\u4e48",
            "\u603b\u7ed3",
            "\u6982\u8ff0",
            "\u5927\u6982\u8bb2",
            "\u89e3\u91ca",
            "\u4ecb\u7ecd",
            "\u5728\u8bb2\u4ec0\u4e48",
            "\u8fd9\u7bc7\u6587\u7ae0",
            "\u8fd9\u7bc7\u8bba\u6587",
            "summary",
            "summarize",
            "explain",
            "what is this paper about",
            "tell me what this paper is about",
        ]
        return any(k in t for k in keywords)

    @staticmethod
    def _is_explicit_search_request(text: str) -> bool:
        if not text:
            return False
        t = str(text).lower()
        markers = [
            "\u627e",
            "\u641c\u7d22",
            "\u68c0\u7d22",
            "\u67e5\u627e",
            "\u5e2e\u6211\u627e",
            "search",
            "find",
            "look up",
        ]
        return any(m in t for m in markers)

    def _guess_paper_id_from_query(self, text: str) -> str:
        query = str(text or "").strip()
        if not query:
            return ""

        for p in self._extract_paths(query):
            base = os.path.basename(p)
            if base and self._is_paper_already_ingested(base):
                return base

        explicit_pdf = re.findall(r"([A-Za-z0-9_\-]+\.pdf)", query, flags=re.IGNORECASE)
        for cand in explicit_pdf:
            if self._is_paper_already_ingested(cand):
                return cand

        tokens = re.findall(r"[A-Za-z][A-Za-z0-9_\-]{3,}", query)
        checked = set()
        for tok in tokens:
            cand = f"{tok}.pdf"
            lower_cand = cand.lower()
            if lower_cand in checked:
                continue
            checked.add(lower_cand)
            if self._is_paper_already_ingested(cand):
                return cand
        return ""

    def _parse_explicit_intent(self, user_text: str) -> Optional[Dict[str, Any]]:
        text = user_text or ""
        if not text.strip():
            return None

        lower = text.lower()
        urls = self._extract_urls(text)
        paths = self._extract_paths(text)

        has_download = any(k in text for k in ["\u4e0b\u8f7d"]) or "download" in lower
        has_ingest = any(k in text for k in ["\u5165\u5e93", "\u5bfc\u5165"]) or "ingest" in lower
        no_ingest = any(k in text for k in ["\u4e0d\u8981\u5165\u5e93", "\u522b\u5165\u5e93", "\u4e0d\u5165\u5e93", "\u53ea\u4e0b\u8f7d"]) or any(
            k in lower for k in ["do not ingest", "don't ingest", "only download"]
        )

        if self._is_summary_request(text) and urls:
            return {
                "next": "Reader",
                "task_payload": {
                    "query": text,
                    "source_url": urls[0],
                    "mode": "summarize_url",
                    "urls": [],
                    "paths": [],
                    "count": 1,
                },
            }

        if self._is_summary_request(text) and paths:
            return {
                "next": "Reader",
                "task_payload": {
                    "query": text,
                    "source_url": "",
                    "mode": "summarize_local",
                    "urls": [],
                    "paths": paths,
                    "count": 1,
                },
            }

        if (has_download or has_ingest) and (urls or paths):
            if has_download and no_ingest:
                mode = "download_only"
            elif has_download and has_ingest:
                mode = "download_and_ingest"
            elif has_download:
                mode = "download_only"
            else:
                mode = "ingest_only"
            return {
                "next": "Ingester",
                "task_payload": {
                    "query": text,
                    "urls": urls,
                    "paths": paths,
                    "mode": mode,
                    "count": 1,
                    "source_url": "",
                },
            }

        # Search only when user explicitly asks searching/finding.
        if self._is_explicit_search_request(text):
            count = self._extract_requested_count(text)
            return {
                "next": "Searcher",
                "task_payload": {
                    "query": text,
                    "count": count if count is not None else 3,
                    "urls": [],
                    "paths": [],
                    "mode": "",
                    "source_url": "",
                },
            }

        return None

    def _is_paper_already_ingested(self, paper_id: str) -> bool:
        try:
            return self.hybrid_engine.db.count_by_paper_id(paper_id) > 0
        except Exception as exc:
            print(f"[Ingester Warning] count_by_paper_id failed for {paper_id}: {exc}")
            return False

    @staticmethod
    def _normalize_pdf_url(url: str) -> str:
        normalized = (url or "").strip().rstrip(".。,，)")
        if "arxiv.org/abs/" in normalized:
            normalized = normalized.replace("/abs/", "/pdf/")
        if "arxiv.org/pdf/" in normalized and not normalized.lower().endswith(".pdf"):
            normalized += ".pdf"
        return normalized

    @staticmethod
    def _extract_pdf_url_from_html(page_text: str, base_url: str) -> str:
        if not page_text:
            return ""

        patterns = [
            r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)["\']',
            r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']citation_pdf_url["\']',
            r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']',
        ]
        for pat in patterns:
            m = re.search(pat, page_text, re.IGNORECASE)
            if not m:
                continue
            candidate = (m.group(1) or "").strip()
            if not candidate:
                continue
            return urllib.parse.urljoin(base_url, candidate)
        return ""

    def _resolve_pdf_download_url(self, url: str) -> str:
        normalized = self._normalize_pdf_url(url)
        lower = normalized.lower()
        if lower.endswith(".pdf"):
            return normalized

        headers = {"User-Agent": "Mozilla/5.0"}

        if "doi.org/" in lower:
            try:
                doi = normalized.split("doi.org/", 1)[1].strip("/")
                if doi:
                    endpoint = f"https://api.openalex.org/works/https://doi.org/{doi}"
                    resp = httpx.get(endpoint, timeout=20.0, headers=headers, follow_redirects=True)
                    if resp.status_code == 200:
                        payload = resp.json()
                        for key in ["best_oa_location", "primary_location"]:
                            loc = payload.get(key) or {}
                            if isinstance(loc, dict):
                                pdf = str(loc.get("pdf_url") or "").strip()
                                if pdf:
                                    return pdf
            except Exception as exc:
                print(f"[Ingester Warning] DOI resolve via OpenAlex failed: {exc}")

        try:
            resp = httpx.get(normalized, timeout=25.0, headers=headers, follow_redirects=True)
            final_url = str(resp.url)
            ctype = (resp.headers.get("content-type") or "").lower()
            if "application/pdf" in ctype or final_url.lower().endswith(".pdf"):
                return final_url

            pdf_in_html = self._extract_pdf_url_from_html(resp.text or "", final_url)
            if pdf_in_html:
                return pdf_in_html
        except Exception as exc:
            print(f"[Ingester Warning] URL resolve failed: {normalized} -> {exc}")

        return normalized

    @staticmethod
    def _safe_pdf_filename_from_url(url: str) -> str:
        parsed = urllib.parse.urlparse(url)
        base = os.path.basename(parsed.path or "")
        base = re.sub(r"[^\w.\-]+", "_", base).strip("._")
        if not base:
            digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
            base = f"paper_{digest}"
        if not base.lower().endswith(".pdf"):
            base += ".pdf"
        return base

    def _download_pdf_to_cache(self, url: str) -> tuple[str, bool]:
        download_dir = os.path.join(os.getcwd(), "downloaded_papers")
        os.makedirs(download_dir, exist_ok=True)

        resolved_url = self._resolve_pdf_download_url(url)
        base_name = self._safe_pdf_filename_from_url(resolved_url)
        local_path = os.path.join(download_dir, base_name)

        if os.path.exists(local_path):
            return local_path, False

        with httpx.stream(
            "GET",
            resolved_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=httpx.Timeout(60.0, connect=15.0),
            follow_redirects=True,
        ) as resp:
            resp.raise_for_status()
            content_type = (resp.headers.get("content-type") or "").lower()
            final_url = str(resp.url).lower()
            is_pdf = "application/pdf" in content_type or final_url.endswith(".pdf") or "octet-stream" in content_type
            if not is_pdf:
                raise RuntimeError(f"resolved url is not a PDF: {resolved_url}")

            with open(local_path, "wb") as fh:
                for chunk in resp.iter_bytes():
                    if chunk:
                        fh.write(chunk)
        return local_path, True

    def _load_cached_markdown_text(self, pdf_base_name: str) -> str:
        paper_root = os.path.join(self.parser.output_root, pdf_base_name)
        if not os.path.exists(paper_root):
            return ""

        md_files = glob.glob(os.path.join(paper_root, "**", "*.md"), recursive=True)
        md_files = [f for f in md_files if not f.endswith(("_layout.md", "_middle.md"))]
        if not md_files:
            return ""

        target = sorted(md_files)[0]
        with open(target, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        return txt

    @staticmethod
    def _extractive_summary(text: str, title_hint: str = "") -> str:
        body = re.sub(r"\s+", " ", (text or "")).strip()
        if not body:
            return "未能读取到论文内容。"

        preview = body[:2400]
        sentences = re.split(r"(?<=[。！？.!?])\s+|(?<=\.)\s+(?=[A-Z])", preview)
        picks = [s.strip() for s in sentences if len(s.strip()) > 20][:6]
        bullets = "\n".join([f"- {s}" for s in picks]) if picks else f"- {preview[:600]}"

        head = f"论文《{title_hint}》内容概览：" if title_hint else "论文内容概览："
        return (
            f"{head}\n"
            "1) 研究主题\n"
            f"{bullets}\n"
            "2) 方法与流程\n"
            "- 基于文中描述整理，当前为抽取式摘要（未使用外部生成模型）。\n"
            "3) 结果与结论\n"
            "- 请结合文中实验和结论章节进一步核对关键指标。"
        )

    def _summarize_local_pdf(self, local_path: str, user_query: str) -> str:
        abs_path = os.path.abspath(local_path)
        if not os.path.exists(abs_path):
            return f"本地文件不存在：{local_path}"

        base_name = os.path.splitext(os.path.basename(abs_path))[0]
        text = self._load_cached_markdown_text(base_name)
        if not text:
            docs = self.parser.parse_pdf(abs_path, paper_id=os.path.basename(abs_path))
            text = "\n\n".join(doc.page_content for doc in docs[:20])
        if not text:
            return "未能读取到论文内容。"

        context = text[:18000]
        system = SystemMessage(
            content=(
                "你是学术论文助手。请只基于提供的论文内容，用中文给出简明总结。"
                "输出包含：1) 研究问题 2) 方法 3) 主要结果 4) 局限性。"
                "禁止编造未在内容中出现的结论。"
            )
        )
        user = HumanMessage(content=f"用户问题：{user_query}\n\n论文内容节选：\n{context}")
        try:
            res = self.llm_supervisor.invoke([system, user])
            return str(res.content).strip()
        except Exception as exc:
            print(f"[Reader Warning] summarize local via LLM failed: {exc}")
            return self._extractive_summary(text, title_hint=os.path.basename(abs_path))

    def _summarize_pdf_url(self, source_url: str, user_query: str) -> str:
        local_path, _ = self._download_pdf_to_cache(source_url)
        base_name = os.path.splitext(os.path.basename(local_path))[0]

        text = self._load_cached_markdown_text(base_name)
        if not text:
            # Fallback to parser if markdown cache does not exist yet.
            docs = self.parser.parse_pdf(local_path, paper_id=os.path.basename(local_path))
            text = "\n\n".join(doc.page_content for doc in docs[:20])

        if not text:
            return "未能读取到论文内容。"

        context = text[:18000]
        system = SystemMessage(
            content=(
                "你是学术论文助手。请只基于提供的论文内容，用中文给出简明总结。"
                "输出包含：1) 研究问题 2) 方法 3) 主要结果 4) 局限性。"
                "禁止编造未在内容中出现的结论。"
            )
        )
        user = HumanMessage(content=f"用户问题：{user_query}\n\n论文内容节选：\n{context}")
        try:
            res = self.llm_supervisor.invoke([system, user])
            return str(res.content).strip()
        except Exception as exc:
            print(f"[Reader Warning] summarize url via LLM failed: {exc}")
            return self._extractive_summary(text, title_hint=os.path.basename(local_path))

    def supervisor_node(self, state: AgentState):
        print("[Supervisor] Routing decision...")

        human_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        latest_user_text = human_messages[-1].content if human_messages else ""

        worker_msgs = self._worker_messages_after_last_user(state["messages"])
        explicit = self._parse_explicit_intent(latest_user_text)

        # If explicit command exists, do exactly one requested worker action and finish.
        if explicit and worker_msgs:
            print("[Supervisor] Explicit user command already executed. Force FINISH.")
            return {"next": "FINISH", "task_payload": {}}
        if explicit and not worker_msgs:
            payload = self._sanitize_payload(explicit["task_payload"])
            print(f"[Supervisor] explicit decision={explicit['next']} payload={payload}")
            return {"next": explicit["next"], "task_payload": payload}

        if worker_msgs:
            last_name = getattr(worker_msgs[-1], "name", "")
            if last_name == "Searcher":
                print("[Supervisor] Searcher finished. Force FINISH for this turn.")
                return {"next": "FINISH", "task_payload": {}}

        if len(worker_msgs) >= 2:
            last_name = getattr(worker_msgs[-1], "name", "")
            prev_name = getattr(worker_msgs[-2], "name", "")
            if last_name == prev_name:
                print(f"[Supervisor] Repeated worker '{last_name}' detected. Force FINISH.")
                return {"next": "FINISH", "task_payload": {}}

        # Deterministic fallback: user questions default to Reader (local KB),
        # search only runs when explicit search intent is detected.
        if not self.enable_supervisor_llm:
            if self._is_explicit_search_request(latest_user_text):
                payload = self._sanitize_payload(
                    {
                        "query": latest_user_text,
                        "count": self._extract_requested_count(latest_user_text) or 3,
                        "urls": [],
                        "paths": [],
                        "mode": "",
                        "source_url": "",
                    }
                )
                print(f"[Supervisor] deterministic decision=Searcher payload={payload}")
                return {"next": "Searcher", "task_payload": payload}

            payload = self._sanitize_payload(
                {
                    "query": latest_user_text,
                    "count": 1,
                    "urls": self._extract_urls(latest_user_text),
                    "paths": self._extract_paths(latest_user_text),
                    "mode": "",
                    "source_url": "",
                }
            )
            print(f"[Supervisor] deterministic decision=Reader payload={payload}")
            return {"next": "Reader", "task_payload": payload}

        system_prompt = SystemMessage(
            content=(
                "You are an academic workflow coordinator. Decide the NEXT node only once per step.\n"
                "Available nodes: Searcher, Ingester, Reader, FINISH.\n"
                "Rules:\n"
                "1) Respect exact requested paper count from user text.\n"
                "2) If user asks download/ingest, do not route to search unless asked.\n"
                "3) If a worker already produced usable result for this turn, return FINISH.\n"
                "Output JSON only:\n"
                "{\n"
                "  \\\"next\\\": \\\"Searcher\\\" | \\\"Ingester\\\" | \\\"Reader\\\" | \\\"FINISH\\\",\n"
                "  \\\"payload\\\": {\n"
                "    \\\"query\\\": \\\"...\\\",\n"
                "    \\\"count\\\": 3,\n"
                "    \\\"urls\\\": [\\\"http...\\\"],\n"
                "    \\\"paths\\\": [\\\"/tmp/file.pdf\\\"],\n"
                "    \\\"mode\\\": \\\"download_only|ingest_only|download_and_ingest|summarize_url\\\",\n"
                "    \\\"source_url\\\": \\\"http...\\\"\n"
                "  }\n"
                "}"
            )
        )

        recent_context = []
        for msg in state["messages"][-6:]:
            if isinstance(msg, AIMessage) and len(str(msg.content)) > 1000:
                text = str(msg.content)
                text = text[:260] + "\n...[truncated]...\n" + text[-140:]
                recent_context.append(AIMessage(content=text, name=getattr(msg, "name", None)))
            else:
                recent_context.append(msg)

        raw_text = ""
        try:
            response = self.llm_supervisor.invoke([system_prompt] + recent_context)
            raw_text = str(response.content).strip()
            json_text = self._extract_json_text(raw_text)
            decision = json.loads(json_text)

            next_node = decision.get("next", "FINISH")
            if next_node not in ["Searcher", "Ingester", "Reader", "FINISH"]:
                next_node = "FINISH"

            payload = self._sanitize_payload(decision.get("payload", {}))

            requested_count = self._extract_requested_count(latest_user_text)
            if requested_count is not None and next_node == "Searcher":
                payload["count"] = requested_count

            # Hard guard: for actionable URL/path operations, trust only user-provided URLs/paths.
            extracted_urls = self._extract_urls(latest_user_text)
            extracted_paths = self._extract_paths(latest_user_text)
            if next_node in ["Ingester", "Reader"]:
                payload["urls"] = extracted_urls
                payload["paths"] = extracted_paths
            else:
                if extracted_urls:
                    payload["urls"] = extracted_urls
                if extracted_paths:
                    payload["paths"] = extracted_paths

        except Exception as exc:
            print(f"[Supervisor Error] JSON parse failed: {exc}. Fallback deterministic Reader. raw={raw_text}")
            next_node = "Reader"
            payload = self._sanitize_payload(
                {
                    "query": latest_user_text,
                    "count": 1,
                    "urls": self._extract_urls(latest_user_text),
                    "paths": self._extract_paths(latest_user_text),
                    "mode": "",
                    "source_url": "",
                }
            )

        print(f"[Supervisor] decision={next_node} payload={payload}")
        return {"next": next_node, "task_payload": payload}

    def searcher_node(self, state: AgentState):
        print("[Worker] Searcher running...")
        payload = state.get("task_payload", {})
        query = str(payload.get("query", "")).strip()
        count = payload.get("count", 3)

        human_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        latest_user_text = human_messages[-1].content if human_messages else ""

        if not query:
            query = latest_user_text

        requested_count = self._extract_requested_count(latest_user_text)
        if requested_count is not None:
            count = requested_count

        try:
            count = int(count)
        except Exception:
            count = 3
        count = min(max(count, 1), 15)

        try:
            result = self.searcher.search_papers(query, max_results=count)
        except Exception as exc:
            result = f"[Error] Search task failed: {exc}"

        return {"messages": [AIMessage(content=f"[Search Result]:\n{result}", name="Searcher")]}

    def ingester_node(self, state: AgentState):
        print("[Worker] Ingester running...")
        payload = state.get("task_payload", {})
        urls = payload.get("urls", [])
        paths = payload.get("paths", [])
        mode = str(payload.get("mode", "")).strip() or "download_and_ingest"
        self._set_progress("ingester", message="准备开始入库任务", current=0, total=max(len(urls) + len(paths), 1))

        downloaded_list = []
        already_downloaded_list = []
        ingested_list = []
        already_list = []
        fail_list = []

        # Local path handling
        processed_items = 0
        total_items = max(len(paths) + len(urls), 1)
        for local_path in paths:
            try:
                if not os.path.exists(local_path):
                    fail_list.append(f"{local_path} (path not found)")
                    processed_items += 1
                    self._set_progress("ingester", message=f"本地路径不存在：{local_path}", current=processed_items, total=total_items)
                    continue

                pdf_files = [local_path] if os.path.isfile(local_path) else glob.glob(os.path.join(local_path, "*.pdf"))
                for pdf in pdf_files:
                    base_name = os.path.basename(pdf)
                    if mode in {"ingest_only", "download_and_ingest"}:
                        if self._is_paper_already_ingested(base_name):
                            already_list.append(base_name)
                            print(f"[Ingester] skip already ingested: {base_name}")
                            processed_items += 1
                            self._set_progress("ingester", message=f"已在库，跳过：{base_name}", current=processed_items, total=total_items)
                            continue

                        docs = self.parser.parse_pdf(pdf, paper_id=base_name)
                        if docs:
                            self.hybrid_engine.ingest_documents(docs)
                            ingested_list.append(base_name)
                        processed_items += 1
                        self._set_progress("ingester", message=f"已处理本地文件：{base_name}", current=processed_items, total=total_items)
                    else:
                        already_downloaded_list.append(base_name)
                        processed_items += 1
                        self._set_progress("ingester", message=f"本地文件已存在：{base_name}", current=processed_items, total=total_items)
            except Exception as exc:
                fail_list.append(f"{local_path} ({exc})")
                print(f"[Ingester Error] local handling failed: {local_path} -> {exc}")
                processed_items += 1
                self._set_progress("ingester", message=f"处理失败：{local_path}", current=processed_items, total=total_items)

        # URL handling
        for raw_url in urls:
            try:
                normalized_url = self._normalize_pdf_url(raw_url)
                base_name = normalized_url.split("/")[-1]
                if not base_name.lower().endswith(".pdf"):
                    base_name += ".pdf"

                if mode in {"ingest_only", "download_and_ingest"} and self._is_paper_already_ingested(base_name):
                    already_list.append(base_name)
                    print(f"[Ingester] skip already ingested: {base_name}")
                    processed_items += 1
                    self._set_progress("ingester", message=f"已在库，跳过：{base_name}", current=processed_items, total=total_items)
                    continue

                local_path, downloaded_now = self._download_pdf_to_cache(normalized_url)
                if downloaded_now:
                    downloaded_list.append(os.path.basename(local_path))
                elif mode == "download_only":
                    already_downloaded_list.append(os.path.basename(local_path))

                if mode in {"ingest_only", "download_and_ingest"}:
                    docs = self.parser.parse_pdf(local_path, paper_id=os.path.basename(local_path))
                    if docs:
                        self.hybrid_engine.ingest_documents(docs)
                        ingested_list.append(os.path.basename(local_path))
                processed_items += 1
                self._set_progress("ingester", message=f"已处理链接文件：{os.path.basename(local_path)}", current=processed_items, total=total_items)
            except Exception as exc:
                fail_list.append(f"{raw_url} ({exc})")
                print(f"[Ingester Error] url handling failed: {raw_url} -> {exc}")
                processed_items += 1
                self._set_progress("ingester", message=f"链接处理失败：{raw_url}", current=processed_items, total=total_items)

        report = "Ingestion pipeline report\n"
        if downloaded_list:
            report += f"- Downloaded: {len(downloaded_list)} files\n"
        if already_downloaded_list:
            report += f"- Already downloaded: {len(already_downloaded_list)} files\n"
        if ingested_list:
            report += f"- Ingested: {len(ingested_list)} files\n"
        if already_list:
            report += f"- Already ingested: {len(already_list)} files\n"
        if fail_list:
            report += f"- Failed or missing: {len(fail_list)} files\n"
            for item in fail_list[:5]:
                report += f"  - {item}\n"
            if len(fail_list) > 5:
                report += f"  - ... and {len(fail_list) - 5} more\n"
        if not urls and not paths:
            report = "No valid URL or local path was provided."
        success_count = len(downloaded_list) + len(already_downloaded_list) + len(ingested_list) + len(already_list)
        if not urls and not paths:
            self._set_progress("ingester_failed", message="未提供有效 URL 或本地路径", current=1, total=1)
        elif fail_list and success_count == 0:
            self._set_progress("ingester_failed", message="入库任务失败", current=1, total=1)
        elif fail_list:
            self._set_progress("ingester_done_with_errors", message="入库任务完成（含失败）", current=1, total=1)
        else:
            self._set_progress("ingester_done", message="入库任务完成", current=1, total=1)

        return {"messages": [AIMessage(content=f"[Ingest Result]:\n{report}", name="Ingester")]}

    def reader_node(self, state: AgentState):
        print("[Worker] Reader running...")
        payload = state.get("task_payload", {})
        query = str(payload.get("query", "")).strip()
        source_url = str(payload.get("source_url", "")).strip()
        mode = str(payload.get("mode", "")).strip()

        human_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        latest_user_text = human_messages[-1].content if human_messages else ""

        if not query:
            if len(human_messages) >= 2:
                query = f"Context: {human_messages[-2].content}\nQuery: {human_messages[-1].content}"
            else:
                query = latest_user_text

        urls_in_query = self._extract_urls(query)
        paths_in_query = self._extract_paths(query)
        if not source_url and urls_in_query:
            source_url = urls_in_query[0]

        if mode == "summarize_local" or (paths_in_query and self._is_summary_request(latest_user_text or query)):
            try:
                self._set_progress("reader", message="正在读取并总结本地论文内容", current=0, total=1)
                summary = self._summarize_local_pdf(paths_in_query[0], latest_user_text or query)
                self._set_progress("reader_done", message="论文总结完成", current=1, total=1)
                return {"messages": [AIMessage(content=f"[Analysis Result]:\n{summary}", name="Reader")]}
            except Exception as exc:
                result = f"[Error] Local summary failed: {exc}"
                return {"messages": [AIMessage(content=f"[Analysis Result]:\n{result}", name="Reader")]}

        if mode == "summarize_url" or (source_url and self._is_summary_request(latest_user_text or query)):
            try:
                self._set_progress("reader", message="正在读取并总结论文内容", current=0, total=1)
                summary = self._summarize_pdf_url(source_url, latest_user_text or query)
                self._set_progress("reader_done", message="论文总结完成", current=1, total=1)
                return {"messages": [AIMessage(content=f"[Analysis Result]:\n{summary}", name="Reader")]}
            except Exception as exc:
                result = f"[Error] URL summary failed: {exc}"
                return {"messages": [AIMessage(content=f"[Analysis Result]:\n{result}", name="Reader")]}

        try:
            guessed_paper_id = self._guess_paper_id_from_query(latest_user_text or query)
            result = self.scholar_agent.ask(query, paper_id=guessed_paper_id or None)
        except Exception as exc:
            result = f"[Error] Reader task failed: {exc}"

        return {"messages": [AIMessage(content=f"[Analysis Result]:\n{result}", name="Reader")]}

    def build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("Supervisor", self.supervisor_node)
        workflow.add_node("Searcher", self.searcher_node)
        workflow.add_node("Ingester", self.ingester_node)
        workflow.add_node("Reader", self.reader_node)

        workflow.set_entry_point("Supervisor")

        for node in ["Searcher", "Ingester", "Reader"]:
            workflow.add_edge(node, "Supervisor")

        workflow.add_conditional_edges(
            "Supervisor",
            lambda x: x["next"],
            {"Searcher": "Searcher", "Ingester": "Ingester", "Reader": "Reader", "FINISH": END},
        )

        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)


if __name__ == "__main__":
    workflow_engine = ScholarWorkflow()
    app = workflow_engine.build_graph()

    config = {"configurable": {"thread_id": "scholar_rag_session_01"}, "recursion_limit": 20}

    print("\n=======================================================")
    print(" ScholarRAG Multi-Agent System Initialized")
    print(" (Type 'exit' to quit)")
    print("=======================================================\n")

    while True:
        try:
            query = input("[User] >>> ").strip()
            if not query:
                continue
            if query.lower() in ["exit", "quit"]:
                break

            for event in app.stream({"messages": [HumanMessage(content=query)]}, config):
                for node, node_state in event.items():
                    if node != "Supervisor":
                        print(f"\n{node_state['messages'][-1].content}\n")

        except Exception as exc:
            print(f"\n[Fatal Error] Runtime exception: {exc}\n")
