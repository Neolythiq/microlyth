import os
from microlyth.src.gateway import LocalBGEM3MClient
from microlyth.src.embeddings import LanceDbVectorStore, BaseVectorStore

from microlyth.src.memory import MemoryAccessMode, MemoryEntry
from microlyth.src.memory import ShortTermMemory
from microlyth.src.memory import LongTermMemory
from microlyth.src.memory import UnifiedMemory

def LoadVectorStore() -> BaseVectorStore:
    dbPath = os.path.join(os.path.dirname(__file__), "./spool/test_unified_lancedb")
    os.makedirs(dbPath, exist_ok=True)
    return LanceDbVectorStore(uri=dbPath, tableName="unifiedMemoryDemo_bgeM3", embeddingSize=1024)


if __name__ == "__main__":
    print("Initializing embedding client and vector store...")
    embedderClient = LocalBGEM3MClient(endPoint=r"C:\\Users\\jerem\\Documents\\Repository\\Trilyth-test\\models\\bge-m3")
    vectorStoreInstance = LoadVectorStore()

    # 3. Instantiate the individual memory components with distinct namespaces
    shortTermMemory = ShortTermMemory(mode=MemoryAccessMode.READ_WRITE, capacity=10)
    
    episodicMemory = LongTermMemory(
        mode=MemoryAccessMode.READ_WRITE,
        vectorStore=vectorStoreInstance,
        embedder=embedderClient,
        defaultNamespace="episodic_traces"
    )
    
    semanticMemory = LongTermMemory(
        mode=MemoryAccessMode.READ_WRITE,
        vectorStore=vectorStoreInstance,
        embedder=embedderClient,
        defaultNamespace="semantic_wiki"
    )

    # 4. Wrap them together in UnifiedMemory
    unifiedMemory = UnifiedMemory(
        shortTerm=shortTermMemory,
        episodic=episodicMemory,
        semantic=semanticMemory
    )

    # 5. Populate data across tiers
    print("\n[1] Storing data across memory tiers...")
    
    # Short-Term (Volatile recent turn)
    unifiedMemory.shortTerm.Store(MemoryEntry(
        content="User just asked about database connection pooling limits."
    ))

    # Episodic (Past task execution log)
    unifiedMemory.episodic.Store(MemoryEntry(
        content="Task run #104: Successfully optimized PostgreSQL connection pool size to 50.",
        metadata={"author": "dev_agent"}
    ))

    # Semantic (Factual knowledge base)
    unifiedMemory.semantic.Store(MemoryEntry(
        content="Architecture standard: All production databases must enforce connection pooling and strict timeouts.",
        metadata={"author": "architect"}
    ))

    # 6. Execute a Unified Query across all tiers simultaneously
    searchTerm = "database connection"
    print(f"\n[2] Executing UnifiedQueryAll for: '{searchTerm}'...")
    
    results = unifiedMemory.QueryAll(query=searchTerm)

    for tierName, entries in results.items():
        print(f"\n  [{tierName.upper()} RESULTS]: ({len(entries)} found)")
        for idx, entry in enumerate(entries, 1):
            print(f"    {idx}. {entry.content}")
            if entry.metadata:
               print(f"       Metadata: {entry.metadata}")