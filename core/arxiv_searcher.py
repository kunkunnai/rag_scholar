import logging
import os
import re
import time
import html
import urllib.parse
import xml.etree.ElementTree as ET
from typing import List

import httpx
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logger = logging.getLogger(__name__)


def parse_cn_num(text: str) -> int:
    """Parse Arabic or simple Chinese numerals."""
    mapping = {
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
    text = text.strip()
    return int(text) if text.isdigit() else mapping.get(text, 3)


class ArxivSearcher:
    def __init__(self):
        self.base_url = "https://export.arxiv.org/api/query?"
        self.namespace = {"atom": "http://www.w3.org/2005/Atom"}
        self.http_client = httpx.Client(
            timeout=httpx.Timeout(20.0, connect=8.0),
            follow_redirects=True,
        )
        self.llm_client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_API_BASE"),
            http_client=httpx.Client(timeout=40.0),
        )
        # Keep search resilient under strict RPM limits: disable translation LLM by default.
        self.enable_llm_translation = os.environ.get("RAG_ENABLE_LLM_QUERY_TRANSLATION", "0") == "1"
        # Semantic Scholar is often rate-limited in this environment; keep it optional for latency.
        self.enable_semantic_fallback = os.environ.get("RAG_ENABLE_SEMANTIC_FALLBACK", "0") == "1"
        self.arxiv_api_cooldown_seconds = max(int(os.environ.get("RAG_ARXIV_API_COOLDOWN_SECONDS", "600")), 0)
        self._arxiv_api_cooldown_until = 0.0

    @staticmethod
    def _looks_like_english_keywords(text: str) -> bool:
        text = text.strip()
        if not text:
            return False
        if len(text.split()) > 12:
            return False
        return bool(re.fullmatch(r"[A-Za-z0-9\s\-/_,.+()]+", text))

    @staticmethod
    def _rule_based_cn_keywords(raw_query: str) -> str:
        tokens = []
        if "脑电" in raw_query or "EEG" in raw_query.upper():
            tokens.append("EEG")
        if "情感" in raw_query:
            tokens.append("emotion")
        if "识别" in raw_query:
            tokens.append("recognition")
        if "跨被试" in raw_query:
            tokens.append("cross-subject")
        if "分类" in raw_query:
            tokens.append("classification")
        return " ".join(tokens).strip()

    @staticmethod
    def _extract_ascii_keywords(text: str) -> str:
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-_/+.]{1,24}", text or "")
        stop_words = {
            "paper",
            "papers",
            "article",
            "articles",
            "find",
            "search",
            "about",
            "arxiv",
            "pdf",
        }
        uniq = []
        for tok in tokens:
            t = tok.strip()
            if not t:
                continue
            if t.lower() in stop_words:
                continue
            if t not in uniq:
                uniq.append(t)
        return " ".join(uniq[:8])

    @staticmethod
    def _merge_keywords(*parts: str) -> str:
        uniq = []
        for part in parts:
            for tok in re.split(r"\s+", part or ""):
                token = tok.strip()
                if not token:
                    continue
                lowered = token.lower()
                if lowered in [u.lower() for u in uniq]:
                    continue
                uniq.append(token)
        return " ".join(uniq[:8])

    def _think_and_translate(self, natural_language_query: str) -> str:
        """Extract research topic and translate to concise English keywords."""
        raw_query = natural_language_query.strip()
        if self._looks_like_english_keywords(raw_query):
            return raw_query

        mapped = self._rule_based_cn_keywords(raw_query)
        ascii_kw = self._extract_ascii_keywords(raw_query)
        if mapped and ascii_kw:
            merged = self._merge_keywords(mapped, ascii_kw)
            if merged:
                return merged
        if mapped:
            return mapped
        if ascii_kw:
            return ascii_kw
        if not self.enable_llm_translation:
            return raw_query

        try:
            response = self.llm_client.chat.completions.create(
                model="Qwen/Qwen2.5-7B-Instruct",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract the core academic research topic from user input and "
                            "translate it into 2-5 precise English keywords. "
                            "Only output keywords."
                        ),
                    },
                    {"role": "user", "content": natural_language_query},
                ],
                temperature=0.1,
            )
            text = (response.choices[0].message.content or "").strip()
            text = re.sub(r"\s+", " ", text).strip(" ,;")

            lower_q = raw_query.lower()
            lower_t = text.lower()
            if ("脑电" in raw_query or "eeg" in lower_q) and "eeg" not in lower_t:
                text = f"EEG {text}".strip()
                lower_t = text.lower()
            if "情感" in raw_query and not any(k in lower_t for k in ["emotion", "affect", "affective"]):
                text = f"{text} emotion".strip()
                lower_t = text.lower()
            if "识别" in raw_query and "recognition" not in lower_t:
                text = f"{text} recognition".strip()

            text = re.sub(r"\s+", " ", text).strip()
            return text or raw_query
        except Exception as exc:
            logger.error("[Translation Error] keyword extraction failed: %s", exc)
            return raw_query

    def _synthesize_results(self, user_instruction: str, raw_papers: List[dict]) -> str:
        """Render search results without extra LLM calls to reduce RPM pressure."""
        lines = [f"已找到 {len(raw_papers)} 篇论文："]
        for idx, paper in enumerate(raw_papers, 1):
            summary = re.sub(r"\s+", " ", paper.get("summary", "")).strip()
            if len(summary) > 260:
                summary = summary[:257] + "..."
            lines.extend(
                [
                    f"{idx}. {paper.get('title', 'Untitled')}",
                    f"   - Source: {paper.get('source', 'arXiv')}",
                    f"   - Published: {paper.get('published', 'N/A')}",
                    f"   - PDF: {paper.get('pdf_url', 'N/A')}",
                    f"   - Abstract: {summary or 'N/A'}",
                ]
            )
        return "\n".join(lines)

    def _parse_arxiv_feed(self, feed_xml: str) -> List[dict]:
        root = ET.fromstring(feed_xml)
        papers = []
        for entry in root.findall("atom:entry", self.namespace):
            title_elem = entry.find("atom:title", self.namespace)
            summary_elem = entry.find("atom:summary", self.namespace)
            id_elem = entry.find("atom:id", self.namespace)
            published_elem = entry.find("atom:published", self.namespace)

            title = ((title_elem.text if title_elem is not None else "") or "").replace("\n", " ").strip()
            summary = ((summary_elem.text if summary_elem is not None else "") or "").replace("\n", " ").strip()
            paper_url = ((id_elem.text if id_elem is not None else "") or "").strip()
            published = (published_elem.text or "").strip()[:10] if published_elem is not None else "N/A"

            pdf_url = ""
            for link in entry.findall("atom:link", self.namespace):
                if link.attrib.get("title") == "pdf":
                    pdf_url = link.attrib.get("href", "")
                    break
            if not pdf_url and paper_url:
                pdf_url = paper_url.replace("/abs/", "/pdf/") + ".pdf"

            papers.append(
                {
                    "title": title or "Untitled",
                    "summary": summary or "N/A",
                    "pdf_url": pdf_url or "N/A",
                    "published": published,
                    "source": "arXiv",
                }
            )
        return papers

    def _search_semantic_scholar(self, query: str, max_results: int) -> List[dict]:
        endpoint = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query,
            "limit": max_results,
            "offset": 0,
            "fields": "title,abstract,year,publicationDate,url,externalIds,openAccessPdf",
        }
        headers = {"User-Agent": "ScholarRAG/1.0"}
        api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
        if api_key:
            headers["x-api-key"] = api_key

        resp = self.http_client.get(endpoint, params=params, headers=headers)
        resp.raise_for_status()

        payload = resp.json() if resp.text else {}
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        papers = []

        for row in rows:
            if not isinstance(row, dict):
                continue
            external_ids = row.get("externalIds") or {}
            arxiv_id = external_ids.get("ArXiv") or external_ids.get("ARXIV") or ""
            open_pdf = row.get("openAccessPdf") or {}
            pdf_url = ""

            if isinstance(open_pdf, dict):
                pdf_url = open_pdf.get("url", "") or ""
            if not pdf_url and arxiv_id:
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            if not pdf_url:
                pdf_url = row.get("url", "") or "N/A"

            publication_date = str(row.get("publicationDate") or "").strip()
            year = str(row.get("year") or "").strip()
            published = publication_date[:10] if publication_date else (year if year else "N/A")

            papers.append(
                {
                    "title": (row.get("title") or "Untitled").strip(),
                    "summary": (row.get("abstract") or "N/A").strip(),
                    "pdf_url": pdf_url,
                    "published": published,
                    "source": "Semantic Scholar",
                }
            )
        return papers

    def _search_arxiv_html(self, query: str, max_results: int) -> List[dict]:
        search_url = "https://arxiv.org/search/"
        params = {
            "query": query,
            "searchtype": "all",
            "source": "header",
        }
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = self.http_client.get(search_url, params=params, headers=headers)
        resp.raise_for_status()
        text = resp.text

        blocks = re.findall(r'<li class="arxiv-result">([\s\S]*?)</li>', text)
        papers = []
        for block in blocks:
            title_m = re.search(
                r'<p class="title is-5 mathjax">\s*([\s\S]*?)\s*</p>',
                block,
                re.IGNORECASE,
            )
            abs_m = re.search(r'href="(https?://arxiv\.org/abs/[^"]+)"', block, re.IGNORECASE)
            abstract_m = re.search(
                r'<span class="abstract-full has-text-grey-dark mathjax"[^>]*>([\s\S]*?)</span>',
                block,
                re.IGNORECASE,
            )
            date_m = re.search(r"Submitted\s+([^;,\n<]+)", block, re.IGNORECASE)

            if not abs_m:
                continue

            title_raw = title_m.group(1) if title_m else "Untitled"
            title = html.unescape(re.sub(r"<[^>]+>", "", title_raw)).strip()
            abs_url = abs_m.group(1).strip()
            paper_id = abs_url.rstrip("/").split("/")[-1]
            pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"

            abstract_raw = abstract_m.group(1) if abstract_m else ""
            abstract = html.unescape(re.sub(r"<[^>]+>", "", abstract_raw))
            abstract = re.sub(r"\s+", " ", abstract).strip() or "N/A"

            published = "N/A"
            if date_m:
                published = date_m.group(1).strip()

            papers.append(
                {
                    "title": title or "Untitled",
                    "summary": abstract,
                    "pdf_url": pdf_url,
                    "published": published,
                    "source": "arXiv(Web)",
                }
            )
            if len(papers) >= max_results:
                break
        return papers

    @staticmethod
    def _decode_openalex_abstract(inv_idx: dict) -> str:
        if not isinstance(inv_idx, dict) or not inv_idx:
            return ""
        pairs = []
        for word, positions in inv_idx.items():
            if not isinstance(positions, list):
                continue
            for p in positions:
                if isinstance(p, int):
                    pairs.append((p, word))
        if not pairs:
            return ""
        pairs.sort(key=lambda x: x[0])
        return " ".join(word for _, word in pairs)

    def _search_openalex(self, query: str, max_results: int) -> List[dict]:
        endpoint = "https://api.openalex.org/works"
        params = {
            "search": query,
            "per-page": max(max_results * 2, 6),
            "sort": "publication_year:desc",
            "filter": "type:article|preprint",
        }
        headers = {"User-Agent": "ScholarRAG/1.0"}
        resp = self.http_client.get(endpoint, params=params, headers=headers)
        resp.raise_for_status()

        payload = resp.json() if resp.text else {}
        rows = payload.get("results", []) if isinstance(payload, dict) else []
        papers = []
        seen_titles = set()
        current_year = time.gmtime().tm_year
        for row in rows:
            if not isinstance(row, dict):
                continue
            publication_year = row.get("publication_year")
            if isinstance(publication_year, int) and publication_year > current_year:
                continue

            title = (row.get("title") or "Untitled").strip()
            title_key = title.lower()
            if title_key in seen_titles:
                continue
            seen_titles.add(title_key)

            best = row.get("best_oa_location") or {}
            primary = row.get("primary_location") or {}
            open_pdf = ""
            if isinstance(best, dict):
                open_pdf = best.get("pdf_url") or ""
            if not open_pdf and isinstance(primary, dict):
                open_pdf = primary.get("pdf_url") or ""

            ids = row.get("ids") or {}
            if not open_pdf and isinstance(ids, dict):
                arxiv_abs = ids.get("arxiv") or ""
                if isinstance(arxiv_abs, str) and "arxiv.org/abs/" in arxiv_abs:
                    pid = arxiv_abs.rstrip("/").split("/")[-1]
                    open_pdf = f"https://arxiv.org/pdf/{pid}.pdf"

            # Keep OpenAlex fallback ingest-friendly: only keep records with direct PDF.
            if not open_pdf:
                continue
            pdf_url = open_pdf

            abstract = self._decode_openalex_abstract(row.get("abstract_inverted_index"))
            published = str(publication_year or "N/A")
            papers.append(
                {
                    "title": title,
                    "summary": abstract or "N/A",
                    "pdf_url": pdf_url,
                    "published": published,
                    "source": "OpenAlex",
                }
            )
            if len(papers) >= max_results:
                break
        return papers

    def _fetch_feed(self, url: str) -> str:
        """Fetch Arxiv feed fast; hand over to fallback quickly on failure."""
        try:
            resp = self.http_client.get(url, timeout=httpx.Timeout(8.0, connect=4.0))
            if resp.status_code == 429:
                logger.warning("[Searcher] arXiv rate limited (429), switch fallback immediately")
                raise RuntimeError("arXiv rate limit (429)")
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            raise RuntimeError(f"arxiv request failed: {exc}") from exc

    def search_papers(self, query: str, max_results: int = 3) -> str:
        """Search papers using arXiv first, then fallback to Semantic Scholar."""
        logger.info("[Searcher] query=%s", query)

        match = re.search(r"(\d+|一|二|两|三|四|五|六|七|八|九|十)\s*(?:篇|个|papers?)", query, re.IGNORECASE)
        if match:
            extracted_num = parse_cn_num(match.group(1))
            max_results = min(max(extracted_num, 1), 15)

        smart_query = self._think_and_translate(query)
        logger.info("[Searcher] translated keywords=%s", smart_query)

        arxiv_rate_limited = False
        skip_arxiv_api = self._arxiv_api_cooldown_until > time.time()
        if skip_arxiv_api:
            arxiv_rate_limited = True
            logger.info("[Searcher] skip arXiv API during cooldown window")
        else:
            try:
                tokens = [tok for tok in re.split(r"\s+", smart_query) if tok.strip()]
                if not tokens:
                    tokens = [smart_query]
                query_expr = "+AND+".join([f"all:{urllib.parse.quote(tok)}" for tok in tokens[:8]])
                url = (
                    f"{self.base_url}search_query={query_expr}&start=0&max_results={max_results}"
                    "&sortBy=submittedDate&sortOrder=descending"
                )

                feed_xml = self._fetch_feed(url)
                papers = self._parse_arxiv_feed(feed_xml)
                if papers:
                    return self._synthesize_results(query, papers)
                logger.warning("[Searcher] arXiv returned no paper for query=%s", smart_query)
            except Exception as exc:
                msg = str(exc)
                arxiv_rate_limited = "429" in msg or "rate limit" in msg.lower()
                if arxiv_rate_limited:
                    if self.arxiv_api_cooldown_seconds > 0:
                        self._arxiv_api_cooldown_until = time.time() + self.arxiv_api_cooldown_seconds
                    logger.warning("[Searcher] arXiv rate-limited, fallback chain enabled.")
                else:
                    logger.warning("[Searcher] arXiv failed, fallback chain enabled: %s", exc)

        # Fast fallback 1: arXiv web search page (usually still available when API is rate-limited).
        try:
            papers = self._search_arxiv_html(smart_query or query, max_results=max_results)
            if papers:
                prefix = (
                    "[Info] arXiv API 当前限流（429），已切换到 arXiv 网页检索。\n"
                    if arxiv_rate_limited
                    else "[Info] arXiv API 暂不可用，已切换到 arXiv 网页检索。\n"
                )
                return prefix + self._synthesize_results(query, papers)
        except Exception as html_exc:
            logger.error("[Searcher] arXiv web fallback failed: %s", html_exc)

        # Optional fallback 2: Semantic Scholar.
        if self.enable_semantic_fallback:
            try:
                papers = self._search_semantic_scholar(smart_query or query, max_results=max_results)
                if papers:
                    prefix = (
                        "[Info] arXiv 当前限流（429），已自动切换到备用检索源（Semantic Scholar）。\n"
                        if arxiv_rate_limited
                        else "[Info] arXiv 暂不可用，已自动切换到备用检索源（Semantic Scholar）。\n"
                    )
                    return prefix + self._synthesize_results(query, papers)
            except Exception as fallback_exc:
                logger.error("[Searcher] Semantic Scholar fallback failed: %s", fallback_exc)

        try:
            papers = self._search_openalex(smart_query or query, max_results=max_results)
            if papers:
                prefix = (
                    "[Info] arXiv 当前限流（429），且 Semantic Scholar 不可用，已切换到 OpenAlex。\n"
                    if arxiv_rate_limited
                    else "[Info] arXiv 暂不可用，已切换到 OpenAlex。\n"
                )
                return prefix + self._synthesize_results(query, papers)
        except Exception as openalex_exc:
            logger.error("[Searcher] OpenAlex fallback failed: %s", openalex_exc)

        if arxiv_rate_limited:
            return "[Warning] Arxiv 当前限流（429），所有备用检索源暂不可用，请稍后重试。"
        return "[Warning] 当前检索服务暂不可用，请稍后重试。"
