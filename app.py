import streamlit as st
import os
from src.config_manager import load_config, save_config
from src.llm_manager import get_llm
from src.doc_processor import process_document, generate_blog_long_text

# Page Config
st.set_page_config(page_title="AI Blog Generator", layout="wide")

def main():
    st.title("📝 AI Blog Generator Assistant")
    
    # Load Config
    config = load_config()
    
    # --- Sidebar: Configuration ---
    with st.sidebar:
        st.header("⚙️ Settings")
        
        with st.expander("LLM Configuration", expanded=True):
            provider = st.selectbox("Provider", ["openai", "custom"], index=0 if config.get("llm", {}).get("provider") == "openai" else 1)
            api_key = st.text_input("API Key", value=config.get("llm", {}).get("api_key", ""), type="password")
            base_url = st.text_input("Base URL", value=config.get("llm", {}).get("base_url", "https://api.openai.com/v1"))
            model_name = st.text_input("Model Name", value=config.get("llm", {}).get("model_name", "gpt-3.5-turbo"))
            temperature = st.slider("Temperature", 0.0, 1.0, config.get("llm", {}).get("temperature", 0.7))
            
            if st.button("Save LLM Settings"):
                config["llm"] = {
                    "provider": provider,
                    "api_key": api_key,
                    "base_url": base_url,
                    "model_name": model_name,
                    "temperature": temperature
                }
                save_config(config)
                st.success("Saved!")

        with st.expander("Prompt Configuration", expanded=False):
            default_prompt = config.get("prompts", {}).get("blog_generation", "")
            prompt_template = st.text_area("Blog Generation Prompt", value=default_prompt, height=300)
            
            if st.button("Save Prompt"):
                if "prompts" not in config:
                    config["prompts"] = {}
                config["prompts"]["blog_generation"] = prompt_template
                save_config(config)
                st.success("Prompt Saved!")

    # --- Main Area ---
    st.markdown("""
    Upload a text file, and I will rewrite it into a well-structured blog post based on your settings.
    """)
    
    uploaded_file = st.file_uploader("Upload Source Text (.txt, .md)", type=["txt", "md"])
    
    if uploaded_file is not None:
        file_content = uploaded_file.read().decode("utf-8")
        
        with st.expander("View Source Content"):
            st.text(file_content[:1000] + ("..." if len(file_content) > 1000 else ""))
        
        if st.button("🚀 Generate Blog Post"):
            if not config.get("llm", {}).get("api_key"):
                st.error("Please configure the API Key in the sidebar first.")
                return

            with st.spinner("Processing document and generating blog... This may take a while for long texts."):
                try:
                    # 1. Initialize LLM
                    llm = get_llm(config)
                    
                    # 2. Process Document (Split)
                    # Using a slightly smaller chunk size to be safe with context windows
                    docs = process_document(file_content)
                    st.info(f"Document processed into {len(docs)} chunks.")

                    # 3. Generate
                    current_prompt = config.get("prompts", {}).get("blog_generation", "")
                    result = generate_blog_long_text(llm, docs, current_prompt)
                    
                    st.success("Generation Complete!")
                    st.markdown("### Generated Blog Post")
                    st.markdown("---")
                    st.markdown(result)
                    st.markdown("---")
                    
                    # Download button
                    st.download_button(
                        label="Download Blog (.md)",
                        data=result,
                        file_name="generated_blog.md",
                        mime="text/markdown"
                    )
                    
                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()
