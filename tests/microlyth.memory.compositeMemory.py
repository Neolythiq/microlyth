import os
from microlyth.src.gateway import LocalBGEM3MClient
from microlyth.src.embeddings import LanceDbVectorStore, BaseVectorStore

from microlyth.src.memory import MemoryAccessMode, MemoryEntry
from microlyth.src.memory import CompositeMemory
from microlyth.src.memory import LongTermMemory

def LoadVectorStore() -> BaseVectorStore:
    dbPath = os.path.join(os.path.dirname(__file__), "./spool/test_composite_lancedb")
    os.makedirs(dbPath, exist_ok=True)
    return LanceDbVectorStore(uri=dbPath, tableName="compositeMemoryDemo_bgeM3", embeddingSize=1024)


if __name__ == "__main__":
    print("Initializing embedding client and vector store...")
    embedderClient = LocalBGEM3MClient(endPoint=r"C:\\Users\\jerem\\Documents\\Repository\\Trilyth-test\\models\\bge-m3")
    vectorStoreInstance = LoadVectorStore()

    # 1. Initialize the CompositeMemory container
    compositeMemory = CompositeMemory(mode=MemoryAccessMode.READ_WRITE)

    # 2. Register different specialized stores into the composite container
    
    # Store A: Global Company Wiki (Semantic)
    wikiMemory = LongTermMemory(
        mode=MemoryAccessMode.READ, 
        vectorStore=vectorStoreInstance, 
        embedder=embedderClient, 
        defaultNamespace="company_wiki"
    )
    compositeMemory.RegisterStore(
        namespace="companyWiki",
        description="Official company policies, guidelines, and architecture standards.",
        targetRole="semantic",
        store=wikiMemory
    )

    # Store B: User Episodic Logs (Episodic) - Set as default write target
    episodicMemory = LongTermMemory(
        mode=MemoryAccessMode.READ_WRITE, 
        vectorStore=vectorStoreInstance, 
        embedder=embedderClient, 
        defaultNamespace="user_episodes_john"
    )
    compositeMemory.RegisterStore(
        namespace="userEpisodes",
        description="Past task runs, execution history, and problem-solving logs for John.",
        targetRole="episodic",
        store=episodicMemory,
        isDefaultWriteTarget=True
    )

    # 3. Store entries using CompositeMemory routing
    print("\n[1] Storing entries into composite memory...")
    
    # Writes to the default target ("userEpisodes") automatically
    compositeMemory.Store(MemoryEntry(
        content="Successfully debugged PostgreSQL connection leak by setting max pool size to 50."
    ))

    # Explicitly writes to the company wiki store
    wikiMemory.Store(MemoryEntry(
        content="Company standard: All microservices must use connection pooling and structured logging."
    ))

    # 4. Query specific vs aggregate namespaces
    print("\n[2] Querying specific store ('companyWiki')...")
    wikiResults = compositeMemory.Retrieve(query="microservices standard", targetStoreName="companyWiki")
    for entry in wikiResults:
        print(f"  - Wiki Match: {entry.content}")

    print("\n[3] Executing aggregate global query across all stores...")
    globalResults = compositeMemory.Retrieve(query="connection")
    for entry in globalResults:
        print(f"  - Aggregate Match: {entry.content}")