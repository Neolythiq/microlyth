import os
import shutil
from microlyth.src.embeddings import LanceDbVectorStore, VectorSearchQuery


def main() -> None:
    # 1. Setup a temporary directory for local LanceDB storage
    dbPath = os.path.join(os.path.dirname(__file__), "./spool/test_lancedb")
    print(dbPath)
    if os.path.exists(dbPath):
        #shutil.rmtree(dbPath)
        pass

    print(f"Initializing LanceDbVectorStore at '{dbPath}'...")
    
    # Note: Our default schema expects 1536-dimensional vectors (e.g., OpenAI text-embedding-3-small)
    vectorStore = LanceDbVectorStore(uri=dbPath, tableName="agentMemoryDemo")

    # 2. Mock some embedding vectors (1536 floats)
    # In a real app, you would use an embedder like OpenAI, Cohere, or local SentenceTransformers.
    mockVectorA = [0.1] * 1536
    mockVectorB = [0.9] * 1536
    mockVectorC = [0.5] * 1536

    print(mockVectorA)

    # 3. Upsert records into the database
    print("\n[1] Upserting memory records...")
    
    vectorStore.Upsert(
        id="mem_001",
        content="PostgreSQL connection pools are capped at 50 in production to prevent resource exhaustion.",
        vector=mockVectorA,
        metadata={"category": "database", "author": "dev_team", "importance": "high"}
    )

    vectorStore.Upsert(
        id="mem_002",
        content="User prefers asynchronous Python code patterns and strict TypeScript typing.",
        vector=mockVectorB,
        metadata={"category": "user_preference", "author": "alice", "importance": "medium"}
    )

    vectorStore.Upsert(
        id="mem_003",
        content="Troubleshooting guide: How to patch legacy auth token expiration bugs.",
        vector=mockVectorC,
        metadata={"category": "debugging", "author": "dev_team", "importance": "high"}
    )
    print("Successfully upserted 3 records.")

    # 4. Perform a Hybrid Search (combining text keyword query + dense vector)
    print("\n[2] Executing Hybrid Search (Query: 'PostgreSQL connection pools')...")
    hybridQuery = VectorSearchQuery(
        textQuery="PostgreSQL connection pools",
        denseVector=mockVectorA,
        limit=2
    )
    results = vectorStore.Search(hybridQuery)
    
    for idx, record in enumerate(results, 1):
        print(f"  {idx}. ID: {record.id} | Score: {record.score:.4f}")
        print(f"     Content: {record.content}")
        print(f"     Metadata: {record.metadata}")

    # 5. Perform a Filtered Full-Text Search using Metadata Expressions
    print("\n[3] Executing Text Search with Metadata Filter (category == 'user_preference')...")
    filteredQuery = VectorSearchQuery(
        textQuery="TypeScript typing",
        limit=5,
        filterCondition="metadata LIKE '%user_preference%'"
    )
    filteredResults = vectorStore.Search(filteredQuery)

    for idx, record in enumerate(filteredResults, 1):
        print(f"  {idx}. ID: {record.id} | Score: {record.score:.4f}")
        print(f"     Content: {record.content}")

    # Clean up test database directory after run
    if os.path.exists(dbPath):
        shutil.rmtree(dbPath)
    print("\nDemo completed and test files cleaned up successfully!")


if __name__ == "__main__":
    main()