from langchain_ollama import OllamaEmbeddings

def get_embeddings():
    return OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://ollama:11434"   # if Ollama is another Docker service
        # base_url="http://host.docker.internal:11434"  # if Ollama runs on your host
    )