import os
import pickle
import tempfile
import threading
from typing import Any, Dict, List, Optional

import numpy as np
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

load_dotenv()


class ScholarAgent:
    def __init__(
        self,
        retriever_engine,
        cache_threshold: float = 0.95,
        cache_file: str = "semantic_cache.pkl",
        max_cache_size: int = 2000,
    ):
        self.retriever = retriever_engine
        self.llm = ChatOpenAI(
            model="Qwen/Qwen2.5-72B-Instruct",
            max_tokens=2048,
            temperature=0.1,
        )

        self.cache_file = cache_file
        self.cache_threshold = float(cache_threshold)
        self.max_cache_size = max(int(max_cache_size), 1)

        self.cache_data: List[Dict[str, Any]] = []
        self._cache_lock = threading.RLock()
        self._load_cache()

    def _load_cache(self):
        if not os.path.exists(self.cache_file):
            return

        try:
            with open(self.cache_file, "rb") as f:
                loaded = pickle.load(f)
        except Exception as exc:
            print(f"[Semantic Cache Error] Failed loading cache: {exc}")
            return

        if not isinstance(loaded, list):
            return

        cleaned: List[Dict[str, Any]] = []
        for item in loaded:
            if not isinstance(item, dict):
                continue
            if "vector" not in item or "question" not in item or "answer" not in item:
                continue
            cleaned.append(item)

        with self._cache_lock:
            self.cache_data = cleaned[-self.max_cache_size :]

        print(f"[Semantic Cache] Loaded {len(self.cache_data)} records")

    def _save_cache_locked(self):
        target_path = os.path.abspath(self.cache_file)
        os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile("wb", delete=False, dir=os.path.dirname(target_path) or ".") as f:
                pickle.dump(self.cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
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

    def check_cache(self, query: str, paper_id: str = None) -> Optional[str]:
        with self._cache_lock:
            if not self.cache_data:
                return None
            snapshot = list(self.cache_data)

        try:
            query_vector = np.asarray(self.retriever.embeddings.embed_query(query), dtype=np.float32)
            if query_vector.size == 0:
                return None

            scoped = []
            target_pid = str(paper_id or "")
            for item in snapshot:
                item_pid = str(item.get("paper_id", "") or "")
                if item_pid == target_pid:
                    scoped.append(item)
            if not scoped:
                return None

            cached_vectors = np.asarray([item["vector"] for item in scoped], dtype=np.float32)
            if cached_vectors.ndim != 2 or cached_vectors.shape[0] == 0:
                return None

            dot_products = np.dot(cached_vectors, query_vector)
            norms = np.linalg.norm(cached_vectors, axis=1) * np.linalg.norm(query_vector)
            norms = np.where(norms == 0, 1e-8, norms)
            similarities = dot_products / norms

            max_idx = int(np.argmax(similarities))
            max_score = float(similarities[max_idx])

            if max_score >= self.cache_threshold:
                matched = scoped[max_idx]
                print(f"\n[Cache HIT] similarity={max_score:.3f} | query={matched['question']}\n")
                return matched["answer"]
        except Exception as exc:
            print(f"[Cache Error] Similarity calculation failed: {exc}")

        print("\n[Cache MISS] running full retrieve+generate pipeline\n")
        return None

    def add_to_cache(self, query: str, answer: str, paper_id: str = None):
        try:
            query_vector = np.asarray(self.retriever.embeddings.embed_query(query), dtype=np.float32)
            if query_vector.size == 0:
                return
        except Exception:
            return

        with self._cache_lock:
            self.cache_data.append(
                {
                    "vector": query_vector,
                    "question": query,
                    "answer": answer,
                    "paper_id": str(paper_id or ""),
                }
            )
            if len(self.cache_data) > self.max_cache_size:
                self.cache_data = self.cache_data[-self.max_cache_size :]
            try:
                self._save_cache_locked()
            except Exception:
                pass

    def ask(self, query: str, paper_id: str = None) -> str:
        cached_answer = self.check_cache(query, paper_id=paper_id)
        if cached_answer:
            return cached_answer

        retrieve_res = self.retrieve({"original_question": query, "paper_id": paper_id})
        gen_res = self.generate({"original_question": query, "documents": retrieve_res["documents"]})
        final_answer = gen_res.get("generation", "Failed to generate answer")

        self.add_to_cache(query, final_answer, paper_id=paper_id)
        return final_answer

    def retrieve(self, state: dict):
        query = state.get("current_question", state["original_question"])
        paper_id = state.get("paper_id")

        print(f"[Retriever] query={query}")
        docs = self.retriever.retrieve_and_rerank(query, top_k=12, paper_id=paper_id)
        return {"documents": docs, "current_question": query, "paper_id": paper_id}

    def generate(self, state: dict):
        print("[Generator] invoking LLM")

        docs = state.get("documents", [])[:5]
        question = state.get("original_question")

        context_text = ""
        for i, doc in enumerate(docs):
            context_text += f"[Citation {i}]\n{doc.page_content}\n\n"

        prompt_text = f"""You are a professional academic research assistant.
Answer the user's question strictly based on the provided context.
If the context contains parsed markdown tables, use them precisely.

[Context]
{context_text}

[User Question]
{question}
"""

        msg = HumanMessage(content=prompt_text)

        try:
            response = self.llm.invoke([msg])
            return {"generation": response.content}
        except Exception as exc:
            print(f"[Generator Error] LLM invocation failed: {exc}")
            fallback_lines = []
            for i, doc in enumerate(docs):
                text = " ".join(str(doc.page_content).split())
                if len(text) > 240:
                    text = text[:237] + "..."
                fallback_lines.append(f"- 片段{i+1}: {text}")
            if not fallback_lines:
                fallback_lines.append("- 未检索到可用内容片段。")
            fallback = (
                "当前生成模型不可用，以下为基于知识库检索片段的摘要：\n"
                + "\n".join(fallback_lines)
            )
            return {"generation": fallback}
