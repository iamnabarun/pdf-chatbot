import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
import chromadb

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

st.set_page_config(
    page_title="PDF ChatBot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif;
    background-color: #f8f9fb;
}
[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e8eaed;
}
[data-testid="stHeader"] { background: transparent; }
.chat-header {
    padding: 24px 0 8px;
    border-bottom: 1px solid #e8eaed;
    margin-bottom: 24px;
}
.chat-header h1 {
    font-size: 26px;
    font-weight: 600;
    color: #1a1a2e;
    margin: 0;
    letter-spacing: -0.01em;
}
.chat-header p { font-size: 13px; color: #6b7280; margin: 4px 0 0; }
.msg-user { display: flex; justify-content: flex-end; margin: 12px 0; }
.msg-user .bubble {
    background: #4f46e5; color: white;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    max-width: 70%; font-size: 14px; line-height: 1.6;
}
.msg-bot { display: flex; justify-content: flex-start; margin: 12px 0; }
.msg-bot .bubble {
    background: #ffffff; color: #1a1a2e;
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    max-width: 70%; font-size: 14px; line-height: 1.6;
    border: 1px solid #e8eaed;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.source-box {
    background: #f1f5f9; border: 1px solid #e2e8f0;
    border-radius: 8px; padding: 10px 14px; margin-top: 8px;
    font-size: 12px; color: #64748b;
    font-family: 'JetBrains Mono', monospace;
}
.status-ready {
    background: #f0fdf4; border: 1px solid #86efac;
    border-radius: 8px; padding: 10px 14px;
    font-size: 13px; color: #166534; margin-bottom: 16px;
}
.status-empty { text-align: center; padding: 60px 20px; color: #9ca3af; }
.status-empty .icon { font-size: 40px; margin-bottom: 12px; }
.status-empty p { font-size: 14px; margin: 0; }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


def build_chain(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    if not documents:
        raise ValueError("Could not read this PDF. It may be scanned or image-based.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    chunks = [c for c in chunks if c.page_content.strip()]
    if not chunks:
        raise ValueError("No readable text found in this PDF.")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    client = chromadb.EphemeralClient()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        client=client,
        collection_name="pdf_rag"
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    prompt = PromptTemplate(
        template="""You are a helpful assistant that answers questions
strictly based on the provided document context.

If the answer is not in the context, say:
"I couldn't find this information in the uploaded document."

Do not use outside knowledge. Do not make up answers.

Context:
{context}

Question: {question}

Answer:""",
        input_variables=["context", "question"]
    )

    llm = ChatGoogleGenerativeAI(model="gemma-3-12b-it", temperature=0.2)

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    return chain


with st.sidebar:
    st.markdown("### 📄 PDF ChatBot")
    st.markdown("Upload any PDF and ask questions from it.")
    st.markdown("---")

    api_key = os.getenv("GOOGLE_API_KEY", "")
    if not api_key:
        api_key = st.text_input(
            "Google Gemini API Key",
            type="password",
            placeholder="AIzaSy...",
            help="Get free key at aistudio.google.com"
        )
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
    else:
        st.success("✓ API key loaded from .env")

    st.markdown("---")

    uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_pdf is not None:
        if uploaded_pdf.name != st.session_state.pdf_name:
            if not os.getenv("GOOGLE_API_KEY"):
                st.error("Please enter your Gemini API key first.")
            else:
                with st.spinner(f"Processing {uploaded_pdf.name}..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_pdf.read())
                        tmp_path = tmp.name
                    try:
                        chain = build_chain(tmp_path)
                        st.session_state.qa_chain = chain
                        st.session_state.pdf_name = uploaded_pdf.name
                        st.session_state.messages = []
                        st.success("Ready! Ask anything below.")
                    except Exception as e:
                        st.error(f"Error: {e}")
                    finally:
                        os.unlink(tmp_path)

    if st.session_state.pdf_name:
        st.markdown(f"""
        <div class='status-ready'>
            ✓ <strong>{st.session_state.pdf_name}</strong><br>Loaded and indexed
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.button("📤 Upload new PDF", use_container_width=True):
        st.session_state.messages = []
        st.session_state.qa_chain = None
        st.session_state.pdf_name = None
        st.rerun()

    st.markdown("<div style='font-size:11px;color:#9ca3af;margin-top:16px;'>Gemini 2.0 Flash Lite · LangChain · ChromaDB</div>", unsafe_allow_html=True)


st.markdown("""
<div class='chat-header'>
    <h1>📄 PDF ChatBot</h1>
    <p>Upload a PDF → ask questions → answers come strictly from your document</p>
</div>
""", unsafe_allow_html=True)

if not st.session_state.messages:
    if st.session_state.pdf_name:
        st.markdown(f"""
        <div class='status-empty'>
            <div class='icon'>💬</div>
            <p><strong>{st.session_state.pdf_name}</strong> is ready.<br>Ask your first question below!</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='status-empty'>
            <div class='icon'>📄</div>
            <p>Upload a PDF from the sidebar to get started.</p>
        </div>
        """, unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class='msg-user'><div class='bubble'>{msg['content']}</div></div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='msg-bot'><div class='bubble'>{msg['content']}</div></div>
            """, unsafe_allow_html=True)
            if msg.get("sources"):
                with st.expander("📎 Source pages", expanded=False):
                    for src in msg["sources"]:
                        pg = src.metadata.get("page", "?")
                        preview = src.page_content[:200].replace("\n", " ")
                        st.markdown(f"""
                        <div class='source-box'>
                            <strong>Page {int(pg)+1}</strong><br>{preview}...
                        </div>
                        """, unsafe_allow_html=True)

if st.session_state.qa_chain:
    question = st.chat_input("Ask anything from your PDF...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("Searching document..."):
            try:
                result = st.session_state.qa_chain.invoke({"query": question})
                answer = result["result"]
                sources = result.get("source_documents", [])
            except Exception as e:
                answer = f"Error: {e}"
                sources = []
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })
        st.rerun()
else:
    st.chat_input("Upload a PDF first...", disabled=True)