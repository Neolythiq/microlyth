import os
from microlyth.src.gateway import LocalBGEM3MClient
from microlyth.src.embeddings import LanceDbVectorStore, VectorSearchQuery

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
    client = LocalBGEM3MClient(endPoint=r"C:\\Users\\jerem\\Documents\\Repository\\Trilyth-test\\models\\bge-m3")
    vectorStore = loadVectorStore()
    
    sampleText = [
        "this car is a racing car",
        "this horse is a racing stalion",
        "We call Rocky, the boxer, the Italian Stalion",
        "This rock is very impressive for bouldering",
        "I need to fix my car",
        "Going to the countryside for riding horses",
        "I will do some siteseing in the country side this weekend",
        "great, going to watch some race this weekend"
    ]

    for idx, text in enumerate(sampleText, 1):
        print(text)
        embedding = client.GetEmbedding(text)['dense_vecs'][0]
        print(embedding)

        vectorStore.Upsert(
            id=f"mem_{idx}",
            content=text,
            vector=embedding,
            metadata={"category": "stuff", "author": "Johnny", "importance": "not so high"}
        )

    query1 = "I am seeing some horses in the riverside, and there are some rocks as well!"
    embedding = client.GetEmbedding(query1)['dense_vecs'][0]
    hybridQuery = VectorSearchQuery(
        #textQuery=query1,
        denseVector=embedding,
        limit=5
    )
    results = vectorStore.Search(hybridQuery)
    
    for idx, record in enumerate(results, 1):
        print(f"  {idx}. ID: {record.id} | Score: {record.score:.4f}")
        print(f"     Content: {record.content}")
        print(f"     Metadata: {record.metadata}")