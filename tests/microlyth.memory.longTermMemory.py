import os
from microlyth.src.gateway import LocalBGEM3MClient
from microlyth.src.embeddings import LanceDbVectorStore

from microlyth.src.memory import MemoryAccessMode, MemoryEntry
from microlyth.src.memory import LongTermMemory

def loadVectorStore() -> None:
    # 1. Setup a temporary directory for local LanceDB storage
    dbPath = os.path.join(os.path.dirname(__file__), "./spool/test_lancedb")
    print(dbPath)
    if os.path.exists(dbPath):
        #shutil.rmtree(dbPath)
        pass

    print(f"Initializing LanceDbVectorStore at '{dbPath}'...")
    vectorStore = LanceDbVectorStore(uri=dbPath, tableName="agentMemoryDemo_bge-m3", embeddingSize=1024)
    return vectorStore

if __name__ == "__main__":
    embedderClient = LocalBGEM3MClient(endPoint=r"C:\\Users\\jerem\\Documents\\Repository\\Trilyth-test\\models\\bge-m3")
    vectorStoreInstance = loadVectorStore()

    # 2. Instantiate LongTermMemory with a specific namespace
    longTermMemory = LongTermMemory(
        mode=MemoryAccessMode.READ_WRITE,
        vectorStore=vectorStoreInstance,
        embedder=embedderClient,
        defaultNamespace="engineeringWiki"
    )

    # 3. Store sample knowledge entries
    print("\n[1] Storing documents into LongTermMemory...")
    longTermMemory.Store(MemoryEntry(
        content="PostgreSQL connection pools are strictly capped at 50 in production clusters.",
        metadata={"category": "database", "author": "devTeam"}
    ))
    longTermMemory.Store(MemoryEntry(
        content="Microlyth agents use a composite memory architecture with isolated short-term buffers.",
        metadata={"category": "architecture", "author": "architect"}
    ))
    print("Successfully stored entries.")

    # 4. Retrieve entries using hybrid/semantic search
    print("\n[2] Searching LongTermMemory for 'database connection limits'...")
    searchResults = longTermMemory.Retrieve(query="database connection limits", limit=2)
    
    for idx, entry in enumerate(searchResults, 1):
        print(f"  {idx}. Content: {entry.content}")
        print(f"     Metadata: {entry.metadata}")