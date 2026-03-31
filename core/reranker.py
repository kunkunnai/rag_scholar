import logging
import os
from typing import List

import requests
from dotenv import load_dotenv
from langchain_core.documents import Document
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

load_dotenv()
logger = logging.getLogger(__name__)


class ScholarReranker:
    def __init__(self):
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("[Reranker Error] OPENAI_API_KEY is missing")

        self.url = os.environ.get("RERANK_API_URL", "https://api.siliconflow.cn/v1/rerank")
        self.timeout = float(os.environ.get("RERANK_TIMEOUT_SECONDS", "15"))
        self.model_name = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

        self.session = requests.Session()
        retry = Retry(
            total=2,
            backoff_factor=0.4,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("POST",),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=128)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def rerank(self, query: str, documents: List[Document], top_k: int = 3) -> List[Document]:
        """Call remote rerank API with retry, timeout and connection pooling."""
        if not documents:
            return []

        payload = {
            "model": self.model_name,
            "query": query,
            "documents": [doc.page_content for doc in documents],
            "top_n": max(int(top_k), 1),
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = self.session.post(self.url, json=payload, headers=headers, timeout=self.timeout)
            if response.status_code != 200:
                logger.warning("[Reranker] API failed status=%s body=%s", response.status_code, response.text)
                return documents[:top_k]

            results = response.json().get("results", [])
            ranked_docs: List[Document] = []
            for item in results:
                idx = item.get("index")
                if isinstance(idx, int) and 0 <= idx < len(documents):
                    ranked_docs.append(documents[idx])

            return ranked_docs if ranked_docs else documents[:top_k]
        except Exception as exc:
            logger.warning("[Reranker] request exception: %s", exc)
            return documents[:top_k]
