# AI Blog Generator

A Streamlit-based assistant to convert text documents into structured blog posts using LLMs.

## Features
- **Web Interface**: Easy-to-use Streamlit UI.
- **Long Text Support**: Automatically splits long texts and uses Map-Reduce strategies to process them.
- **Configurable LLM**: Switch between OpenAI, Local LLMs (Ollama), or compatible endpoints.
- **Custom Prompts**: Edit and save your generation prompts directly in the UI.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the application:
   ```bash
   streamlit run app.py
   ```

3. Configuration:
   - Open the sidebar in the app.
   - Enter your LLM details (API Key, Base URL).
   - Adjust the prompt if needed.
   - Upload a file and click Generate.
