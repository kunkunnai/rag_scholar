import hashlib
import logging
import threading
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models

logger = logging.getLogger(__name__)


class QdrantManager:
    """Thread-safe manager for local persisted Qdrant collections."""

    def __init__(
        self,
        collection_name: str = "scholar_papers",
        vector_size: int = 1024,
        persist_dir: str = "./qdrant_db",
        batch_size: int = 256,
    ):
        self.client = QdrantClient(path=persist_dir)
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.batch_size = max(int(batch_size), 1)
        self._io_lock = threading.RLock()
        self._init_collection()

    def _init_collection(self):
        """Ensure the target collection exists before serving queries."""
        with self._io_lock:
            collections_response = self.client.get_collections()
            collection_names = [c.name for c in collections_response.collections]

            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
                logger.info("[Qdrant] Collection created: %s", self.collection_name)
            else:
                logger.info("[Qdrant] Collection loaded: %s", self.collection_name)

    @staticmethod
    def _build_point_id(text: str, metadata: Dict[str, Any]) -> int:
        """Create stable uint64 ids to avoid id collisions under concurrent upserts."""
        paper_id = str(metadata.get("paper_id", ""))
        chunk_index = str(metadata.get("chunk_index", ""))
        chunk_id = str(metadata.get("chunk_id", ""))
        raw = f"{paper_id}|{chunk_index}|{chunk_id}|{text}".encode("utf-8")
        digest = hashlib.sha1(raw).hexdigest()
        return int(digest[:16], 16)

    def upsert_vectors(self, texts: List[str], vectors: List[List[float]], metadatas: List[Dict[str, Any]]):
        """Batch upsert vectors with stable ids and write-side locking."""
        if not texts:
            return

        if not (len(texts) == len(vectors) == len(metadatas)):
            raise ValueError("texts, vectors and metadatas must have the same length")

        points = [
            models.PointStruct(
                id=self._build_point_id(texts[i], metadatas[i]),
                vector=vectors[i],
                payload={"text": texts[i], "meta": metadatas[i]},
            )
            for i in range(len(texts))
        ]

        with self._io_lock:
            for start in range(0, len(points), self.batch_size):
                batch = points[start : start + self.batch_size]
                self.client.upsert(collection_name=self.collection_name, points=batch)

        logger.info("[Qdrant] Upserted %s points", len(points))

    def search_vectors(
        self,
        query_vector: List[float],
        limit: int = 15,
        query_filter: Optional[models.Filter] = None,
    ):
        """Vector nearest-neighbor search with read-side lock for local DB safety."""
        with self._io_lock:
            return self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=limit,
                query_filter=query_filter,
            )

    def count_by_paper_id(self, paper_id: str) -> int:
        """Count vectors by paper_id metadata for fast 'already ingested' checks."""
        if not paper_id:
            return 0

        query_filter = models.Filter(
            must=[models.FieldCondition(key="meta.paper_id", match=models.MatchValue(value=paper_id))]
        )
        with self._io_lock:
            res = self.client.count(
                collection_name=self.collection_name,
                count_filter=query_filter,
                exact=True,
            )
        return int(getattr(res, "count", 0) or 0)
