from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
import os
from openai import OpenAI

def get_available_models(config):
    """
    Fetch available models from the provider.
    Returns a list of model names.
    """
    provider = config.get("llm", {}).get("provider", "openai").lower()
    api_key = config.get("llm", {}).get("api_key", "")
    base_url = config.get("llm", {}).get("base_url", "")
    
    if not api_key:
        return []

    try:
        if provider in ["openai", "custom"]:
            client = OpenAI(
                api_key=api_key,
                base_url=base_url if base_url else None
            )
            models = client.models.list()
            return sorted([model.id for model in models.data])
        elif provider == "ollama":
            # For Ollama, we might need a different approach or requests
            # Assuming standard Ollama API which might be compatible or specific
            # For now, returning empty list or hardcoded if strictly required, 
            # but user likely uses OpenAI-compatible interface.
            pass
    except Exception as e:
        print(f"Error fetching models: {e}")
        return []
    
    return []

def get_llm(config):
    """
    Factory function to initialize LLM based on configuration.
    """
    provider = config.get("llm", {}).get("provider", "openai").lower()
    api_key = config.get("llm", {}).get("api_key", "")
    base_url = config.get("llm", {}).get("base_url", "")
    model_name = config.get("llm", {}).get("model_name", "gpt-3.5-turbo")
    temperature = config.get("llm", {}).get("temperature", 0.7)

    if provider == "openai":
        return ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_key=api_key,
            openai_api_base=base_url if base_url else None
        )
    elif provider == "ollama":
        # Example for local Ollama support if needed in future
        return ChatOllama(
            model=model_name,
            base_url=base_url if base_url else "http://localhost:11434",
            temperature=temperature
        )
    # Add other providers (Azure, etc.) here as needed
    
    # Fallback or raise error
    raise ValueError(f"Unsupported LLM provider: {provider}")
