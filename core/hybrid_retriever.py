import concurrent.futures
import contextlib
import hashlib
import logging
import os
import pickle
import tempfile
import threading
from typing import Dict, List, Optional

import jieba
import torch
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from peft import PeftModel
from qdrant_client.http import models
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig, PreTrainedModel

from core.reranker import ScholarReranker
from db.qdrant_manager import QdrantManager

load_dotenv()
logger = logging.getLogger(__name__)


@contextlib.contextmanager
def suppress_quantization_to_error():
    """Suppress non-critical 4-bit/8-bit `.to()` errors from quantized models."""
    original_to = PreTrainedModel.to

    def safe_to(self, *args, **kwargs):
        try:
            return original_to(self, *args, **kwargs)
        except ValueError as exc:
            if "4-bit" in str(exc) or "8-bit" in str(exc):
                return self
            raise

    PreTrainedModel.to = safe_to
    try:
        yield
    finally:
        PreTrainedModel.to = original_to


class LocalQLoRAEmbeddings(Embeddings):
    def __init__(self, base_model_name: str = "BAAI/bge-m3", peft_model_path: str = "./fine_tuned_bge_m3_eeg_qlora"):
        logger.info("[Embedding] Loading embedding model")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        self.device = torch.device("cpu")
        self._inference_lock = threading.Lock()
        self.batch_size = max(int(os.getenv("EMBEDDING_BATCH_SIZE", "16")), 1)

        model_args = {}
        if self.device.type == "cuda":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model_args = {
                "quantization_config": quantization_config,
                "device_map": {"": 0},
            }

        with suppress_quantization_to_error():
            base_model = AutoModel.from_pretrained(base_model_name, **model_args)

            if os.path.exists(peft_model_path):
                self.model = PeftModel.from_pretrained(base_model, peft_model_path, device_map=model_args.get("device_map"))
                logger.info("[Embedding] Loaded LoRA adapter weights")
            else:
                self.model = base_model
                logger.warning("[Embedding] LoRA adapter not found, using base model")

        if self.device.type != "cuda":
            self.model.to(self.device)

        self.model.eval()

    def _get_embedding(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        autocast_ctx = torch.cuda.amp.autocast if self.device.type == "cuda" else contextlib.nullcontext
        with self._inference_lock, torch.inference_mode(), autocast_ctx():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0]
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            all_embeddings.extend(self._get_embedding(batch_texts))
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        return self._get_embedding([text])[0]


class HybridRetrieverEngine:
    def __init__(self, bm25_persist_file: str = "bm25_data.pkl"):
        self.embeddings = LocalQLoRAEmbeddings()
        self.db = QdrantManager(collection_name="scholar_papers", vector_size=1024)
        self.reranker = ScholarReranker()

        self.bm25_persist_file = bm25_persist_file
        self._state_lock = threading.RLock()
        self._search_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(int(os.getenv("RETRIEVAL_SEARCH_WORKERS", "4")), 2),
            thread_name_prefix="hybrid-search",
        )

        self.global_bm25_index: Optional[BM25Okapi] = None
        self.paper_bm25_indices: Dict[str, BM25Okapi] = {}
        self.all_docs: List[Document] = []
        self.paper_docs: Dict[str, List[Document]] = {}

        self._load_bm25()

    def close(self):
        self._search_executor.shutdown(wait=False, cancel_futures=True)

    def _load_bm25(self):
        if not os.path.exists(self.bm25_persist_file):
            return

        try:
            with open(self.bm25_persist_file, "rb") as f:
                data = pickle.load(f)
        except Exception as exc:
            logger.error("[Loader Error] Failed loading BM25 cache: %s", exc)
            return

        with self._state_lock:
            self.global_bm25_index = data.get("global_index")
            self.paper_bm25_indices = data.get("paper_indices", {})
            self.all_docs = data.get("all_docs", [])
            self.paper_docs = data.get("paper_docs", {})

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [w for w in jieba.lcut(text.lower()) if w.strip()]

    def _safe_save_bm25(self):
        with self._state_lock:
            data = {
                "global_index": self.global_bm25_index,
                "paper_indices": self.paper_bm25_indices,
                "all_docs": self.all_docs,
                "paper_docs": self.paper_docs,
            }

        target_path = os.path.abspath(self.bm25_persist_file)
        os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile("wb", delete=False, dir=os.path.dirname(target_path) or ".") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                os.fsync(f.fileno())
                tmp_path = f.name
            os.replace(tmp_path, target_path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _rebuild_bm25_locked(self):
        for pid, docs in self.paper_docs.items():
            tokenized_corpus = [self._tokenize(doc.page_content) for doc in docs]
            self.paper_bm25_indices[pid] = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        global_corpus = [self._tokenize(doc.page_content) for doc in self.all_docs]
        self.global_bm25_index = BM25Okapi(global_corpus) if global_corpus else None

    def ingest_documents(self, documents: List[Document]):
        if not documents:
            return

        logger.info("[Ingest] Ingesting %s chunks", len(documents))

        texts = [doc.page_content for doc in documents]
        vectors = self.embeddings.embed_documents(texts)
        metas = [doc.metadata for doc in documents]

        self.db.upsert_vectors(texts, vectors, metas)

        with self._state_lock:
            self.all_docs.extend(documents)
            for doc in documents:
                pid = str(doc.metadata.get("paper_id", "unknown"))
                self.paper_docs.setdefault(pid, []).append(doc)

            self._rebuild_bm25_locked()

        self._safe_save_bm25()
        logger.info("[Ingest] Hybrid index refresh completed")

    @staticmethod
    def _doc_id(doc: Document) -> str:
        chunk_id = doc.metadata.get("chunk_id")
        if chunk_id:
            return str(chunk_id)
        return hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()

    def _rrf_fusion(self, bm25_docs: List[Document], vector_docs: List[Document], k: int = 60) -> List[Document]:
        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for docs in (bm25_docs, vector_docs):
            for rank, doc in enumerate(docs):
                doc_id = self._doc_id(doc)
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
                doc_map[doc_id] = doc

        sorted_docs = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
        return [doc_map[doc_id] for doc_id, _ in sorted_docs]

    def _search_vector(self, query: str, top_k: int, paper_id: Optional[str] = None) -> List[Document]:
        query_filter = None
        if paper_id:
            query_filter = models.Filter(
                must=[models.FieldCondition(key="meta.paper_id", match=models.MatchValue(value=paper_id))]
            )

        try:
            query_vector = self.embeddings.embed_query(query)
            results = self.db.search_vectors(query_vector, limit=max(top_k * 3, top_k), query_filter=query_filter)
            return [Document(page_content=res.payload["text"], metadata=res.payload["meta"]) for res in results]
        except Exception as exc:
            logger.error("[Error] Vector search failed: %s", exc)
            return []

    def _search_bm25(self, query: str, top_k: int, paper_id: Optional[str] = None) -> List[Document]:
        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        with self._state_lock:
            if paper_id and paper_id in self.paper_bm25_indices and self.paper_bm25_indices[paper_id]:
                return self.paper_bm25_indices[paper_id].get_top_n(
                    tokenized_query,
                    self.paper_docs.get(paper_id, []),
                    n=max(top_k * 3, top_k),
                )

            if self.global_bm25_index and self.all_docs:
                return self.global_bm25_index.get_top_n(
                    tokenized_query,
                    self.all_docs,
                    n=max(top_k * 3, top_k),
                )

        return []

    def retrieve_and_rerank(self, query: str, top_k: int = 5, paper_id: Optional[str] = None) -> List[Document]:
        top_k = max(int(top_k), 1)
        logger.info("[Retriever] query=%s scope=%s", query, paper_id or "global")

        future_vec = self._search_executor.submit(self._search_vector, query, top_k, paper_id)
        future_bm25 = self._search_executor.submit(self._search_bm25, query, top_k, paper_id)

        vector_docs = future_vec.result()
        bm25_docs = future_bm25.result()

        if not vector_docs and not bm25_docs:
            logger.warning("[Retriever] No documents matched")
            return []

        fused_docs = self._rrf_fusion(bm25_docs, vector_docs)

        try:
            return self.reranker.rerank(query, fused_docs, top_k=top_k)
        except Exception as exc:
            logger.error("[Rerank Error] Falling back to fused docs: %s", exc)
            return fused_docs[:top_k]

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

