from microlyth.src.helpers import GetKeyFromRegistry

if __name__ == "__main__":
    # Example usage
    namespace = "Databricks"  # Replace with your actual key name
    keyName = "endpoint"  # Replace with your actual namespace if needed
    endpoint = GetKeyFromRegistry(keyName, namespace=namespace)
    
    if endpoint:
        print(f"Retrieved Endpoint: {endpoint}")
    else:
        print("Failed to retrieve the Endpoint.")