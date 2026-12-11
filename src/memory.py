from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Literal
from enum import Enum

from datetime import datetime

from microlyth.src.embeddings import BaseVectorStore
from microlyth.src.embeddings import VectorSearchQuery
from microlyth.src.gateway import EmbeddingModel

class MemoryAccessMode(Enum):
    DISABLED = "Disabled"
    READ = "Read"
    WRITE = "Write"
    READ_WRITE = "ReadWrite"

@dataclass
class MemoryEntry:
    """Standard container for items stored in any Microlyth memory engine."""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    memoryId: Optional[str] = None

@dataclass
class EnhancedMemoryEntry(MemoryEntry):
    """Extended memory entry supporting classification tags."""
    tags: List[str] = field(default_factory=list)


class BaseMemory(ABC):
    """
    Abstract interface for all Microlyth memory providers 
    (ShortTerm, Episodic, Semantic, Procedural, Custom).
    """
    def __init__(self, mode: MemoryAccessMode = MemoryAccessMode.READ_WRITE) -> None:
        self.mode = mode

    @property
    def CanRead(self) -> bool:
        return self.mode in (MemoryAccessMode.READ, MemoryAccessMode.READ_WRITE)

    @property
    def CanWrite(self) -> bool:
        return self.mode in (MemoryAccessMode.WRITE, MemoryAccessMode.READ_WRITE)

    @abstractmethod
    def Store(self, entry: MemoryEntry) -> bool:
        """Stores a new memory entry. Returns True if successful."""
        pass

    @abstractmethod
    def Retrieve(self, query: str, limit: int = 5, **kwargs: Any) -> List[MemoryEntry]:
        """Retrieves relevant memory entries based on query or context."""
        pass

    @abstractmethod
    def Clear(self) -> None:
        """Clears all stored entries in this memory module."""
        pass

class ShortTermMemory(BaseMemory):
    """
    Sliding-window short-term memory supporting chronological order,
    tag filtering, and keyword/word matching.
    """
    def __init__(self, mode: MemoryAccessMode = MemoryAccessMode.READ_WRITE, capacity: int = 15) -> None:
        super().__init__(mode)
        self.capacity = capacity
        self._storage: List[EnhancedMemoryEntry] = []

    def Store(self, entry: EnhancedMemoryEntry) -> bool:
        if not self.CanWrite:
            return False
        
        self._storage.append(entry)
        if len(self._storage) > self.capacity:
            self._storage.pop(0) # Evict oldest entry
        return True

    def Retrieve(
        self, 
        query: Optional[str] = None, 
        tags: Optional[List[str]] = None, 
        limit: int = 5, 
        **kwargs: Any
    ) -> List[MemoryEntry]:
        """
        Retrieves entries with optional tag filtering and keyword word matching.
        """
        if not self.CanRead:
            return []

        matchedEntries: List[EnhancedMemoryEntry] = self._storage

        # 1. Filter by tags if provided
        if tags:
            matchedEntries = [
                entry for entry in matchedEntries 
                if any(tag in entry.tags for tag in tags)
            ]

        # 2. Filter by word / keyword if query string is provided
        if query:
            queryLower = query.lower()
            matchedEntries = [
                entry for entry in matchedEntries 
                if queryLower in entry.content.lower()
            ]

        # 3. Return the last N matching results (respecting sliding window recency)
        return matchedEntries[-limit:]

    def Clear(self) -> None:
        self._storage.clear()


class LongTermMemory(BaseMemory):
    """
    Fully implemented concrete base class handling all vector store 
    and embedding plumbing for long-term storage.
    """
    def __init__(
        self, 
        mode: MemoryAccessMode, 
        vectorStore: BaseVectorStore, 
        embedder: EmbeddingModel,
        defaultNamespace: str = "generalLongTermMemory"
    ) -> None:
        super().__init__(mode)
        self.vectorStore = vectorStore
        self.embedder = embedder
        self.defaultNamespace = defaultNamespace

    def Store(self, entry: MemoryEntry) -> bool:
        if not self.CanWrite:
            return False
        
        vector = self.embedder.GetEmbedding(entry.content)
        entryId = entry.memoryId or f"ltm_{hash(entry.content)}"
        
        entry.metadata["namespace"] = self.defaultNamespace
        
        self.vectorStore.Upsert(
            id=entryId, 
            content=entry.content, 
            vector=vector, 
            metadata=entry.metadata
        )
        return True

    def Retrieve(self, query: str, limit: int = 5, **kwargs: Any) -> List[MemoryEntry]:
        if not self.CanRead:
            return []

        denseVec = None
        if query and query.strip():
            rawEmbedding = self.embedder.GetEmbedding(query)
            if isinstance(rawEmbedding, dict) and "dense_vecs" in rawEmbedding:
                vectorData = rawEmbedding["dense_vecs"][0]
            else:
                vectorData = rawEmbedding

            if hasattr(vectorData, "tolist"):
                denseVec = vectorData.tolist()
            else:
                denseVec = list(map(float, vectorData))

        # FIXED: Use a raw f-string (rf"...") to avoid invalid escape sequence warnings
        filterCondition = rf"metadata LIKE '%\"namespace\": \"{self.defaultNamespace}\"%'"

        searchQuery = VectorSearchQuery(
            textQuery=query,
            denseVector=denseVec,
            limit=limit,
            filterCondition=filterCondition
        )

        records = self.vectorStore.Search(searchQuery)
        return [
            MemoryEntry(content=r.content, metadata=r.metadata, memoryId=r.id)
            for r in records
        ]

    def Clear(self) -> None:
        # TODO: Implement clear logic for this namespace
        pass


class EpisodicMemory(LongTermMemory):
    """Specialized wrapper for past task runs and execution logs."""
    def __init__(self, mode: MemoryAccessMode, vectorStore: BaseVectorStore, embedder: EmbeddingModel) -> None:
        super().__init__(mode, vectorStore, embedder, defaultNamespace="episodicTraces")


class SemanticMemory(LongTermMemory):
    """Specialized wrapper for factual knowledge and documentation."""
    def __init__(self, mode: MemoryAccessMode, vectorStore: BaseVectorStore, embedder: EmbeddingModel) -> None:
        super().__init__(mode, vectorStore, embedder, defaultNamespace="semanticKnowledge")


class UnifiedMemory:
    """Composite container holding all memory types for an agent."""
    def __init__(
        self, 
        shortTerm: BaseMemory, 
        episodic: BaseMemory, 
        semantic: Optional[BaseMemory] = None
    ) -> None:
        self.shortTerm = shortTerm
        self.episodic = episodic
        self.semantic = semantic

    def QueryAll(self, query: str) -> Dict[str, List[MemoryEntry]]:
        """Unified query across all enabled memory modules."""
        return {
            "shortTerm": self.shortTerm.Retrieve(query),
            "episodic": self.episodic.Retrieve(query),
            "semantic": self.semantic.Retrieve(query) if self.semantic else []
        }

    # --- ADDED WRITE MECHANISMS ---
    def StoreShortTerm(self, entry: MemoryEntry) -> bool:
        """Stores an entry into the short-term memory buffer."""
        return self.shortTerm.Store(entry)

    def StoreEpisodic(self, entry: MemoryEntry) -> bool:
        """Stores an entry into episodic memory."""
        return self.episodic.Store(entry)

    def StoreSemantic(self, entry: MemoryEntry) -> bool:
        """Stores an entry into semantic memory if available."""
        if self.semantic:
            return self.semantic.Store(entry)
        return False

    def StoreToTier(self, tierName: str, entry: MemoryEntry) -> bool:
        """Dynamically routes an entry to a specific memory tier by name."""
        if tierName == "shortTerm":
            return self.StoreShortTerm(entry)
        elif tierName == "episodic":
            return self.StoreEpisodic(entry)
        elif tierName == "semantic":
            return self.StoreSemantic(entry)
        else:
            raise ValueError(f"Unknown memory tier: '{tierName}'")


@dataclass
class MemoryStoreDescriptor:
    """Metadata describing a specific underlying memory store for agent routing."""
    namespace: str
    description: str
    targetRole: Literal["episodic", "semantic"]
    store: BaseMemory
    isDefaultWriteTarget: bool = False


class CompositeMemory(BaseMemory):
    """
    Composite memory provider that manages multiple episodic and semantic stores.
    Implements BaseMemory to maintain structural compatibility with CoreEngine.
    """
    def __init__(self, mode: MemoryAccessMode = MemoryAccessMode.READ_WRITE) -> None:
        super().__init__(mode)
        self._stores: Dict[str, MemoryStoreDescriptor] = {}

    def RegisterStore(
        self, 
        namespace: str, 
        description: str, 
        targetRole: Literal["episodic", "semantic"], 
        store: BaseMemory,
        isDefaultWriteTarget: bool = False
    ) -> None:
        """Registers a named memory store with a context description for agent selection."""
        # If this store is designated as the default write target, reset others
        if isDefaultWriteTarget:
            for existingDesc in self._stores.values():
                existingDesc.isDefaultWriteTarget = False

        self._stores[namespace] = MemoryStoreDescriptor(
            namespace=namespace,
            description=description,
            targetRole=targetRole,
            store=store,
            isDefaultWriteTarget=isDefaultWriteTarget
        )

    def GetNamespaceDescriptions(self) -> Dict[str, str]:
        """Returns registered memory namespaces and descriptions for LLM prompt context."""
        return {
            ns: f"[{desc.targetRole.upper()}] {desc.description}" 
            for ns, desc in self._stores.items()
        }

    def Store(self, entry: MemoryEntry, targetStoreName: Optional[str] = None, **kwargs: Any) -> bool:
        """Routes a write operation to a specific registered store or the default write target."""
        if not self.CanWrite:
            return False

        targetDesc: Optional[MemoryStoreDescriptor] = None
        
        if targetStoreName:
            if targetStoreName not in self._stores:
                raise ValueError(f"Target store namespace '{targetStoreName}' is not registered.")
            targetDesc = self._stores[targetStoreName]
        else:
            # Look for the default write target flag
            for desc in self._stores.values():
                if desc.isDefaultWriteTarget:
                    targetDesc = desc
                    break
            # Fallback to the first available store if none are marked default
            if not targetDesc and self._stores:
                targetDesc = next(iter(self._stores.values()))

        if not targetDesc:
            raise ValueError("No memory stores registered in CompositeMemory to route write operation.")

        return targetDesc.store.Store(entry)

    def Retrieve(
        self, 
        query: str, 
        limit: int = 5, 
        targetStoreName: Optional[str] = None, 
        **kwargs: Any
    ) -> List[MemoryEntry]:
        """
        Retrieves entries. If a targetStoreName is given, queries only that store. 
        Otherwise, aggregates results across all registered stores.
        """
        if not self.CanRead:
            return []

        if targetStoreName:
            if targetStoreName not in self._stores:
                return []
            return self._stores[targetStoreName].store.Retrieve(query=query, limit=limit, **kwargs)

        # Aggregate results across all registered stores if no specific target is named
        aggregatedEntries: List[MemoryEntry] = []
        for desc in self._stores.values():
            aggregatedEntries.extend(desc.store.Retrieve(query=query, limit=limit, **kwargs))
            
        return aggregatedEntries[:limit]

    def Clear(self) -> None:
        """Clears all registered underlying stores."""
        for desc in self._stores.values():
            desc.store.Clear()