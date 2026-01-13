from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_core.prompts import PromptTemplate
import os
import shutil

# Simple persistent path for vector db
DB_PATH = "./data/chroma_db"

def process_document(text, chunk_size=2000, chunk_overlap=200):
    """
    Splits the text into chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    texts = text_splitter.split_text(text)
    docs = [Document(page_content=t) for t in texts]
    return docs

def generate_blog_long_text(llm, docs, map_prompt_template, combine_prompt_template):
    """
    Uses Map-Reduce or Refine chain to process long documents.
    For simplicity and better coherence in blogs, we'll use a Map-Reduce approach
    customized for blog writing, or just stuffing if short enough.
    
    If very long, we might need embeddings to retrieve relevant parts, 
    but for "summarize/rewrite as blog" usually we want the whole content.
    Map-Reduce is better for full coverage.
    """
    
    # For a blog post, we usually want to synthesize the whole content.
    # We will use LangChain's load_summarize_chain with 'map_reduce' or 'stuff'.
    
    # Custom prompts
    map_prompt = PromptTemplate(template=map_prompt_template, input_variables=["text"])
    combine_prompt = PromptTemplate(template=combine_prompt_template, input_variables=["text"])
    
    # Check total token count estimation (rough check)
    # If using OpenAI models, 'stuff' limit is usually context window (e.g. 16k, 128k).
    # Since we don't know the exact model context window easily here without an API call,
    # we'll be conservative. If docs > 1, prefer map_reduce to be safe against smaller context models.
    # However, 'stuff' is much higher quality for coherence.
    
    # Let's try to infer if we can stuff based on a conservative 4k/8k limit.
    # A rough char count: 1 token ~= 4 chars. 
    total_chars = sum([len(d.page_content) for d in docs])
    
    # If total chars < 12000 (approx 3k tokens), we try 'stuff' first as it yields better results.
    # Otherwise, default to map_reduce.
    chain_type = "stuff" if total_chars < 12000 else "map_reduce"
    
    print(f"DEBUG: Total chars: {total_chars}, Strategy: {chain_type}")
    
    if chain_type == "stuff":
        chain = load_summarize_chain(llm, chain_type="stuff", prompt=combine_prompt)
    else:
        # For map_reduce, we use the distinct map and combine prompts.
        # token_max controls the max tokens for the 'combine' step. 
        # Increasing this allows for longer final blogs.
        chain = load_summarize_chain(
            llm, 
            chain_type="map_reduce", 
            map_prompt=map_prompt,
            combine_prompt=combine_prompt,
            token_max=12000  # Increased from 3000 to allow larger context in combine step
        )
        
    result = chain.invoke(docs)
    return result["output_text"]

def setup_vector_store(docs, api_key=None, base_url=None):
    """
    Optional: Setup vector store for RAG if the user wants to query the doc 
    instead of just rewriting it. 
    (The current requirement emphasizes 'generating blog doc', implying conversion).
    But if 'segmentation' and 'vector library' are explicitly requested for 'overly long docs',
    it implies we might need RAG or just efficient splitting.
    
    If the goal is "rewrite this 100 page PDF as a blog", Map-Reduce is best.
    If the goal is "write a blog about X based on this knowledge base", RAG is best.
    
    Given "Organize and generate blog docs based on provided text", Map-Reduce is the 
    safer default for "conversion", but I will include a RAG helper just in case.
    """
    
    # Clean previous db
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
        
    embeddings = OpenAIEmbeddings(
        openai_api_key=api_key if api_key else "EMPTY", # Handle cases where we might use local embeddings later
        openai_api_base=base_url
    )
    
    vectorstore = Chroma.from_documents(
        documents=docs, 
        embedding=embeddings, 
        persist_directory=DB_PATH
    )
    return vectorstore
