import streamlit as st
import os
import re
import time
from datetime import datetime
from src.config_manager import load_config, save_config
from src.llm_manager import get_llm, get_available_models
from src.doc_processor import process_document, generate_blog_long_text

# Page Config
st.set_page_config(page_title="AI 博客生成助手", layout="wide")

def extract_title_from_markdown(markdown_text):
    """
    Extracts the first level 1 header (# Title) from markdown text.
    Falls back to a timestamped name if no title is found.
    """
    match = re.search(r'^#\s+(.+)$', markdown_text, re.MULTILINE)
    if match:
        # Clean the title to be filename safe
        title = match.group(1).strip()
        # Remove invalid filename characters
        clean_title = re.sub(r'[\\/*?:">|]', "", title)
        # Limit length to avoid filesystem issues
        return clean_title[:100]
    return f"generated_blog_{int(time.time())}"

def main():
    st.title("📝 AI 博客生成助手")
    
    # Load Config
    config = load_config()
    
    # Initialize session state for models if not present
    if "available_models" not in st.session_state:
        st.session_state["available_models"] = []

    # --- Sidebar: Configuration ---
    with st.sidebar:
        st.header("⚙️ 设置")
        
        with st.expander("LLM 配置", expanded=True):
            provider = st.selectbox("提供商", ["openai", "custom"], index=0 if config.get("llm", {}).get("provider") == "openai" else 1)
            api_key = st.text_input("API 密钥", value=config.get("llm", {}).get("api_key", ""), type="password")
            base_url = st.text_input("基础 URL", value=config.get("llm", {}).get("base_url", "https://api.openai.com/v1"))
            
            # Model Fetching Button
            if st.button("获取模型列表"):
                with st.spinner("正在获取模型列表..."):
                    temp_config = {
                        "llm": {
                            "provider": provider,
                            "api_key": api_key,
                            "base_url": base_url
                        }
                    }
                    models = get_available_models(temp_config)
                    if models:
                        st.session_state["available_models"] = models
                        st.success(f"成功获取 {len(models)} 个模型")
                    else:
                        st.error("无法获取模型列表，请检查配置")

            # Model Selection
            current_model_config = config.get("llm", {}).get("model_name", "gpt-3.5-turbo")
            
            if st.session_state["available_models"]:
                # If current model is not in the list, add it temporarily or warn? 
                # Better to just select it if it exists, or default to index 0
                index = 0
                if current_model_config in st.session_state["available_models"]:
                    index = st.session_state["available_models"].index(current_model_config)
                
                model_name = st.selectbox("选择模型", st.session_state["available_models"], index=index)
            else:
                model_name = st.text_input("模型名称", value=current_model_config)

            temperature = st.slider("温度 (Temperature)", 0.0, 1.0, config.get("llm", {}).get("temperature", 0.7))
            
            if st.button("保存 LLM 设置"):
                config["llm"] = {
                    "provider": provider,
                    "api_key": api_key,
                    "base_url": base_url,
                    "model_name": model_name,
                    "temperature": temperature
                }
                save_config(config)
                st.success("设置已保存！")
                
            if st.button("测试连接"):
                try:
                    # Create a temporary config object for testing
                    test_config = config.copy()
                    test_config["llm"] = {
                        "provider": provider,
                        "api_key": api_key,
                        "base_url": base_url,
                        "model_name": model_name,
                        "temperature": temperature
                    }
                    llm = get_llm(test_config)
                    response = llm.invoke("Hello, are you working?")
                    st.success(f"连接成功！响应: {response.content}")
                except Exception as e:
                    st.error(f"连接失败: {str(e)}")

        with st.expander("提示词配置", expanded=False):
            default_map_prompt = config.get("prompts", {}).get("map_prompt", "")
            default_combine_prompt = config.get("prompts", {}).get("combine_prompt", "")
            
            map_prompt_template = st.text_area("Map 提示词 (摘要)", value=default_map_prompt, height=150)
            combine_prompt_template = st.text_area("Combine 提示词 (生成博客)", value=default_combine_prompt, height=300)
            
            if st.button("保存提示词"):
                if "prompts" not in config:
                    config["prompts"] = {}
                config["prompts"]["map_prompt"] = map_prompt_template
                config["prompts"]["combine_prompt"] = combine_prompt_template
                save_config(config)
                st.success("提示词已保存！")

        with st.expander("高级设置", expanded=False):
            chunk_size = st.number_input("分块大小 (Chunk Size)", value=config.get("processing", {}).get("chunk_size", 2000), step=500)
            chunk_overlap = st.number_input("重叠大小 (Chunk Overlap)", value=config.get("processing", {}).get("chunk_overlap", 200), step=50)
            
            if st.button("保存高级设置"):
                if "processing" not in config:
                    config["processing"] = {}
                config["processing"]["chunk_size"] = chunk_size
                config["processing"]["chunk_overlap"] = chunk_overlap
                save_config(config)
                st.success("高级设置已保存！")

    # --- Main Area ---
    st.markdown("""
    上传文本文件，我将根据您的设置将其重写为结构良好的博客文章。
    """)
    
    # Initialize session state for generated blog
    if "generated_blog" not in st.session_state:
        st.session_state["generated_blog"] = None

    uploaded_file = st.file_uploader("上传源文本 (.txt, .md)", type=["txt", "md"])
    
    if uploaded_file is not None:
        file_content = uploaded_file.read().decode("utf-8")
        
        with st.expander("查看源内容"):
            st.text(file_content[:1000] + ("..." if len(file_content) > 1000 else ""))
        
        if st.button("🚀 生成博客文章"):
            if not config.get("llm", {}).get("api_key"):
                st.error("请先在侧边栏配置 API 密钥。")
                return

            with st.spinner("正在处理文档并生成博客... 长文本可能需要一些时间。"):
                try:
                    # 1. Initialize LLM
                    llm = get_llm(config)
                    
                    # 2. Process Document (Split)
                    # Using a slightly smaller chunk size to be safe with context windows
                    current_chunk_size = config.get("processing", {}).get("chunk_size", 2000)
                    current_chunk_overlap = config.get("processing", {}).get("chunk_overlap", 200)
                    docs = process_document(file_content, chunk_size=current_chunk_size, chunk_overlap=current_chunk_overlap)
                    st.info(f"文档已处理为 {len(docs)} 个块。")

                    # 3. Generate
                    map_prompt = config.get("prompts", {}).get("map_prompt", "")
                    combine_prompt = config.get("prompts", {}).get("combine_prompt", "")
                    
                    result = generate_blog_long_text(llm, docs, map_prompt, combine_prompt)
                    
                    # Save to session state
                    st.session_state["generated_blog"] = result
                    st.success("生成完成！")
                    
                except Exception as e:
                    st.error(f"发生错误: {str(e)}")

        # Display result if available in session state
        if st.session_state["generated_blog"]:
            result = st.session_state["generated_blog"]
            st.markdown("### Generated Blog Post")
            st.markdown("---")
            st.markdown(result)
            st.markdown("---")
            
            # Extract title for filename
            filename_title = extract_title_from_markdown(result)
            
            # Create two columns for actions
            col1, col2 = st.columns(2)
            
            with col1:
                # Download button
                st.download_button(
                    label="📥 下载博客 (.md)",
                    data=result,
                    file_name=f"{filename_title}.md",
                    mime="text/markdown"
                )
            
            with col2:
                # Copy to clipboard instruction (Streamlit doesn't support direct clipboard access easily without components)
                # We use a code block which has a built-in copy button in recent Streamlit versions
                st.markdown("👇 **点击右上角复制按钮复制全文**")
                st.code(result, language="markdown")

if __name__ == "__main__":
    main()