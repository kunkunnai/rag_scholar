import asyncio
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from core.agent_graph import ScholarAgent
from core.hybrid_retriever import HybridRetrieverEngine

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

MAX_CONCURRENT_REQUESTS = max(int(os.getenv("RAG_MAX_CONCURRENT_REQUESTS", "16")), 1)
RAG_PIPELINE_WORKERS = max(int(os.getenv("RAG_PIPELINE_WORKERS", "8")), 2)
RAG_REQUEST_TIMEOUT_SECONDS = max(int(os.getenv("RAG_REQUEST_TIMEOUT_SECONDS", "180")), 1)

app = FastAPI(title="ScholarRAG Enterprise API", version="2.0")

retriever_engine = HybridRetrieverEngine()
scholar_agent = ScholarAgent(retriever_engine)

REQUEST_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
RAG_EXECUTOR = ThreadPoolExecutor(max_workers=RAG_PIPELINE_WORKERS, thread_name_prefix="rag-pipeline")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    paper_id: Optional[str] = None
    require_citation: bool = True


class QueryResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]


def _safe_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    safe: Dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
        else:
            safe[key] = str(value)
    return safe


def _run_rag_pipeline(query: str, paper_id: Optional[str]):
    state = {
        "original_question": query,
        "current_question": query,
        "paper_id": paper_id,
    }
    retrieve_res = scholar_agent.retrieve(state)
    gen_res = scholar_agent.generate(retrieve_res)
    return retrieve_res, gen_res


@app.post("/api/v1/chat", response_model=QueryResponse)
async def chat_with_paper(request: QueryRequest):
    request_id = uuid.uuid4().hex[:8]
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query must not be empty")

    try:
        async with REQUEST_SEMAPHORE:
            loop = asyncio.get_running_loop()
            retrieve_res, gen_res = await asyncio.wait_for(
                loop.run_in_executor(RAG_EXECUTOR, _run_rag_pipeline, query, request.paper_id),
                timeout=RAG_REQUEST_TIMEOUT_SECONDS,
            )

        top_docs = retrieve_res.get("documents", [])
        answer = gen_res.get("generation", "Failed to generate answer.")

        citations: List[Dict[str, Any]] = []
        if request.require_citation:
            for i, doc in enumerate(top_docs):
                citations.append(
                    {
                        "chunk_id": i,
                        "content": doc.page_content,
                        "metadata": _safe_metadata(doc.metadata),
                    }
                )

        return QueryResponse(answer=answer, citations=citations)

    except asyncio.TimeoutError:
        logger.warning("[Timeout] request_id=%s query=%s", request_id, query)
        raise HTTPException(status_code=504, detail="RAG pipeline timeout")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("[Error] request_id=%s failed: %s", request_id, exc)
        raise HTTPException(status_code=500, detail="Internal Server Error")


@app.on_event("shutdown")
def shutdown_event():
    try:
        RAG_EXECUTOR.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass

    try:
        retriever_engine.close()
    except Exception:
        pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
