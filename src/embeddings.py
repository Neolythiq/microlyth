from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class VectorSearchQuery:
    """Parameters for executing a hybrid or dense search query."""
    textQuery: Optional[str] = None
    denseVector: Optional[List[float]] = None
    limit: int = 5
    filterCondition: Optional[str] = None


@dataclass
class SearchResultRecord:
    """Standardized record returned by any vector store provider."""
    id: str
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseVectorStore(ABC):
    """Abstract interface for vector database backends."""

    @abstractmethod
    def Upsert(self, id: str, content: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        """Inserts or updates a record containing text, vector embedding, and metadata."""
        pass

    @abstractmethod
    def Search(self, query: VectorSearchQuery) -> List[SearchResultRecord]:
        """Performs a hybrid (dense + text/sparse) or standalone search."""
        pass

    @abstractmethod
    def Delete(self, id: str) -> None:
        """Deletes a record by its identifier."""
        pass

class LanceDbVectorStore(BaseVectorStore):
    """LanceDB implementation supporting dense vectors and full-text keyword hybrid search."""

    def __init__(self, uri: str = "./data/lancedb", tableName: str = "agentMemory", embeddingSize: int = 1536) -> None:
        import lancedb
        self.db = lancedb.connect(uri)
        self.tableName = tableName
        self.vectorSize = embeddingSize
        self._init_table()

    def _init_table(self) -> None:
        """Initializes or connects to the LanceDB table with a standard schema."""

        import pyarrow as pa
        schema = pa.schema([
            pa.field("id", pa.string()),
            pa.field("content", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), self.vectorSize)), # Default dimension (e.g., OpenAI text-embedding-3-small)
            pa.field("metadata", pa.string()) # Serialized JSON string for custom metadata
        ])

        if self.tableName not in self.db.table_names():
            self.table = self.db.create_table(self.tableName, schema=schema)
            # Create a full-text search index on the 'content' column for BM25/keyword retrieval
            self.table.create_fts_index("content", replace=True)
        else:
            self.table = self.db.open_table(self.tableName)

    def Upsert(self, id: str, content: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        import json
        data = [{
            "id": id,
            "content": content,
            "vector": vector,
            "metadata": json.dumps(metadata)
        }]
        # Upsert logic in LanceDB (add or overwrite matching ID)
        self.table.merge_insert("id").when_matched_update_all().when_not_matched_insert_all().execute(data)

    def Search(self, query: VectorSearchQuery) -> List[SearchResultRecord]:
        import json
        
        # CORRECTED: Use 'is not None' to avoid NumPy/Tensor array ambiguity errors
        hasVector = query.denseVector is not None
        hasText = bool(query.textQuery and query.textQuery.strip())

        if hasVector and hasText:
            # Hybrid Search (Dense Vector + Full Text keyword search combined via RRF)
            searchQuery = (
                self.table.search(query_type="hybrid")
                .text(query.textQuery)
                .vector(query.denseVector)
                .limit(query.limit)
            )
        elif hasText:
            # Text / Keyword search only (FTS)
            searchQuery = (
                self.table.search(query.textQuery, query_type="text")
                .limit(query.limit)
            )
        elif hasVector:
            # Dense Vector Semantic search only
            searchQuery = (
                self.table.search(query.denseVector)
                .limit(query.limit)
            )
        else:
            return []

        # Apply optional metadata filtering expression if provided
        if query.filterCondition:
            searchQuery = searchQuery.where(query.filterCondition)

        df = searchQuery.to_pandas()
        
        results: List[SearchResultRecord] = []
        for _, row in df.iterrows():
            results.append(SearchResultRecord(
                id=row["id"],
                content=row["content"],
                score=float(row.get("_relevance_score", row.get("_distance", 0.0))),
                metadata=json.loads(row["metadata"]) if row["metadata"] else {}
            ))
            
        return results

    def Delete(self, id: str) -> None:
        """Deletes a record by its identifier."""
        pass