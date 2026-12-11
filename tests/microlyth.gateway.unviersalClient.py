from microlyth.src.gateway import UniversalClient

from microlyth.src.helpers import GetKeyFromRegistry

if __name__ == "__main__":

    textGenModelEndpoint = GetKeyFromRegistry("endpoint", namespace="Databricks")
    textGenModelApiKey = GetKeyFromRegistry("apiKey", namespace="Databricks")
    textGenModelName = GetKeyFromRegistry("claude-sonnet-5-5", namespace="Databricks")
    embeddingModelEndpoint = GetKeyFromRegistry("endpoint", namespace="Databricks")
    embeddingModelApiKey = GetKeyFromRegistry("apiKey", namespace="Databricks")
    embeddingModelName = "gte-large-en"

    client = UniversalClient(
        textGenModelEndpoint=textGenModelEndpoint,
        textGenModelApiKey=textGenModelApiKey,
        textGenModelName=textGenModelName,
        embeddingModelEndpoint=embeddingModelEndpoint,
        embeddingModelApiKey=embeddingModelApiKey,
        embeddingModelName=embeddingModelName
    )
    task = "Provide a cookie recipe."
    response = client.GenerateText(task)
    print(response)