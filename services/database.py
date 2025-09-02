import logging
import json
from typing import List, Optional, Dict, Any

import chromadb
from chromadb.utils import embedding_functions

from models.schemas import VectorData as SchemaVectorData, SearchResult

logger = logging.getLogger(__name__)


class ChromaDBService:
    """Async-friendly wrapper around ChromaDB operations used by the API."""

    def __init__(self, persist_directory: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    async def initialize(self) -> None:
        """Hook for startup; ensures default collection exists."""
        try:
            self.get_or_create_collection("default")
            logger.info("ChromaDB initialized and default collection ensured")
        except Exception as exc:
            logger.error(f"Failed to initialize ChromaDB: {exc}")
            raise

    def get_or_create_collection(self, name: str = "default"):
        try:
            collection = self.client.get_or_create_collection(
                name=name,
                embedding_function=self.embedding_fn,
            )
            logger.info(f"Using collection: {name}")
            return collection
        except Exception as exc:
            logger.error(f"Failed to create or get collection {name}: {exc}")
            raise

    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure all metadata values are primitives or JSON strings."""
        safe_meta: Dict[str, Any] = {}
        for key, value in (metadata or {}).items():
            if isinstance(value, (str, int, float, bool)):
                safe_meta[key] = value
            else:
                # Fallback: JSON-stringify complex/nested structures, datetimes, etc.
                safe_meta[key] = json.dumps(value, ensure_ascii=False, default=str)
        return safe_meta

    async def store_vectors(
        self,
        vectors: List[SchemaVectorData],
        metadata: Optional[Dict[str, Any]] = None,
        collection_name: str = "default",
    ) -> None:
        """Store vectors produced by VectorizerService into ChromaDB."""
        try:
            collection = self.get_or_create_collection(collection_name)

            ids = [v.chunk_id for v in vectors]
            embeddings = [v.vector for v in vectors]
            documents = [v.text for v in vectors]

            batch_metadata = {"source": "web"}
            if metadata:
                # Top-level scrape metadata
                batch_metadata.update({"scrape_meta": metadata})

            metadatas: List[Dict[str, Any]] = []
            for v in vectors:
                combined_meta: Dict[str, Any] = {**(v.metadata or {}), **batch_metadata}
                metadatas.append(self._sanitize_metadata(combined_meta))

            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

            logger.info(f"Stored {len(vectors)} vectors in collection: {collection_name}")
        except Exception as exc:
            logger.error(f"Error storing vectors: {exc}")
            raise

    async def similarity_search(
        self,
        query_vector: List[float],
        collection_name: str = "default",
        limit: int = 5,
    ) -> List[SearchResult]:
        try:
            collection = self.get_or_create_collection(collection_name)
            results = collection.query(
                query_embeddings=[query_vector],
                n_results=limit,
                include=["documents", "metadatas", "distances"],
            )

            # Chroma returns lists grouped by query; we used 1 query
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

            response: List[SearchResult] = []
            for doc, meta, dist in zip(documents, metadatas, distances):
                score = float(1.0 - dist) if isinstance(dist, (int, float)) else 0.0
                response.append(
                    SearchResult(
                        text=doc,
                        score=score,
                        metadata=meta or {},
                        source_url=(meta or {}).get("source_url") or (meta or {}).get("url", ""),
                    )
                )
            return response
        except Exception as exc:
            logger.error(f"Similarity search failed: {exc}")
            raise

    async def list_collections(self) -> List[str]:
        try:
            cols = self.client.list_collections()
            return [c.name for c in cols]
        except Exception as exc:
            logger.error(f"Failed to list collections: {exc}")
            raise

    async def delete_collection(self, collection_name: str) -> None:
        try:
            self.client.delete_collection(name=collection_name)
        except Exception as exc:
            logger.error(f"Failed to delete collection {collection_name}: {exc}")
            raise

    async def update_document(
        self,
        doc_id: str,
        new_text: str,
        metadata: Optional[Dict[str, Any]] = None,
        collection_name: str = "default",
    ) -> None:
        try:
            collection = self.get_or_create_collection(collection_name)
            safe_meta = self._sanitize_metadata(metadata or {})
            collection.update(ids=[doc_id], documents=[new_text], metadatas=[safe_meta])
            logger.info(f"Updated document {doc_id} in collection {collection_name}")
        except Exception as exc:
            logger.error(f"Failed to update document {doc_id}: {exc}")
            raise

    async def delete_document(self, doc_id: str, collection_name: str = "default") -> None:
        try:
            collection = self.get_or_create_collection(collection_name)
            collection.delete(ids=[doc_id])
            logger.info(f"Deleted document {doc_id} from collection {collection_name}")
        except Exception as exc:
            logger.error(f"Failed to delete document {doc_id}: {exc}")
            raise
