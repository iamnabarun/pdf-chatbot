# PDF ChatBot — RAG with LangChain + ChromaDB + Gemini

Upload any PDF and ask questions from it. Answers come strictly from your document.

## How it works

1. Upload PDF → LangChain splits it into chunks
2. Chunks embedded into ChromaDB (local vector store)
3. Your question → finds top 4 relevant chunks
4. Gemini reads chunks → forms a clean answer

## Tech Stack

- **LangChain** — RAG pipeline
- **ChromaDB** — vector database
- **Google Gemini 1.5 Flash** — LLM (free tier)
- **Streamlit** — web UI

## Run Locally

```bash
pip install -r requirements.txt

# Add your Gemini API key to .env
# GOOGLE_API_KEY=your_key_here

streamlit run app.py
```

Get free Gemini API key at: https://aistudio.google.com