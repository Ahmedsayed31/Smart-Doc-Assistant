# """Streamlit frontend: talks to the FastAPI backend over HTTP. No RAG logic here."""

# import os
# from socket import timeout
# from urllib.parse import quote

# from fastapi import status

# import httpx
# import streamlit as st

# API_URL = os.getenv("API_URL", "http://localhost:8000")
# # Embedding a PDF and calling the LLM can be slow, so the timeout is generous
# TIMEOUT = httpx.Timeout(120.0)

# st.set_page_config(page_title="Smart Document Assistant")
# st.title("Smart Document Assistant")


# def api_error(response: httpx.Response) -> str:
#     """Turn an error response into a message for the user."""
#     try:
#         return response.json().get("detail", "Unknown error")   # FastAPI puts messages under "detail"
#     except ValueError:
#         return f"Server error ({response.status_code})"


# def fetch_documents() -> list[dict]:
#     response = httpx.get(f"{API_URL}/documents", timeout=TIMEOUT)
#     response.raise_for_status()
#     return response.json()


# # ---------------- sidebar: upload, list, delete ----------------
# with st.sidebar:
#     st.header("Documents")

#     uploaded = st.file_uploader("Upload a PDF", type="pdf")
#     if st.button("Upload") and uploaded is not None:
#         with st.spinner("Processing the PDF..."):
#             response = httpx.post(f"{API_URL}/documnets",
#             files = {"file":(uploaded.name,uploaded.getvalue(),"application/pdf")},
#             timeout=TIMEOUT)


#             if response.status_code == 201:
#                 chunks = response.json()["chunks_added"]
#                 st.success(f"Uploaded {uploaded.name} ({chunks} chunks)")
#                 st.rerun()
#             else:
#                 st.error(api_error(response))

#     try:
#         documents = fetch_documents()
#     except httpx.ConnectError:
#         st.error("Cannot reach the backend. Is it running?")
#         st.stop()   # nothing below makes sense without the backend

#     for doc in documents:
#         name = doc["source"]
#         st.write(f"{name} ({doc["chunks"]} chunks)")
#         if st.button("Delete", key=f"del_{name}"):
#             httpx.delete(
#                 f"{API_URL}/documents/{quote(name, safe='')}",
#                 timeout=TIMEOUT,
#             )
#             st.rerun()

    
# # ---------------- main area: chat ----------------
# if "messages" not in st.session_state:
#     st.session_state.messages = []

# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         st.write(message["content"])

#         for item in message.get("sources",[]):
#             with st.expander(f"{item['source']} - page {item['page']}"):
#                 st.write(item["snippet"])

# question = st.chat_input("Ask about your documents")
# if question:
#     st.session_state.messages.append({"role": "user", "content": question})

#     with st.spinner("Thinking..."):
#         response = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=TIMEOUT)
        
#         sources = []
#     if response.status_code == 200:
#         body = response.json()
#         content = body["answer"]
#         sources = body["sources"]
#     elif response.status_code == 409:
#         content = "Upload a document first."
#     elif response.status_code == 502:
#         content = "The language model is unavailable. Please try again."
#     else:
#         content = api_error(response)

#     st.session_state.messages.append(
#         {"role": "assistant", "content": content, "sources": sources}
#     )
#     st.rerun()   # redraw the page so the new messages appear


"""Streamlit frontend: talks to the FastAPI backend over HTTP. No RAG logic here."""
import os
from urllib.parse import quote

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT = httpx.Timeout(120.0)

st.set_page_config(
    page_title="Smart Document Assistant",
    page_icon="📄",
    layout="wide",
)

# ---------------- style ----------------
st.markdown("""
<style>
    .main .block-container { padding-top: 2rem; max-width: 900px; }
    .hero {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white; padding: 28px 32px; border-radius: 20px;
        margin-bottom: 24px;
    }
    .hero h1 { margin: 0; font-size: 32px; }
    .hero p { margin: 6px 0 0; opacity: .9; }
    .doc-card {
        background: #f8fafc; border: 1px solid #e2e8f0;
        border-radius: 14px; padding: 12px 14px; margin-bottom: 10px;
    }
    .doc-name { font-weight: 600; word-break: break-all; }
    .doc-meta { color: #64748b; font-size: 13px; }
    div[data-testid="stChatMessage"] {
        border-radius: 16px; padding: 4px 8px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>📄 Smart Document Assistant</h1>
    <p>Upload a PDF and ask it anything. Answers come from the document itself, with sources.</p>
</div>
""", unsafe_allow_html=True)

def api_error(response: httpx.Response) -> str:
    try:
        return response.json().get("detail", "Unknown error")
    except ValueError:
        return f"Server error ({response.status_code})"

def fetch_documents() -> list[dict]:
    response = httpx.get(f"{API_URL}/documents", timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("📚 Documents")

    uploaded = st.file_uploader("Upload a PDF", type="pdf", label_visibility="collapsed")

    if uploaded is not None:
        st.caption(f"Selected: **{uploaded.name}**")

    if st.button("⬆️ Upload", type="primary", use_container_width=True, disabled=uploaded is None):
        with st.spinner("Processing the PDF..."):
            response = httpx.post(
                f"{API_URL}/documents",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                timeout=TIMEOUT,
            )
        if response.status_code == 201:
            st.success(f"Done. {response.json()['chunks_added']} chunks added.")
            st.rerun()
        else:
            st.error(api_error(response))

    st.divider()

    try:
        documents = fetch_documents()
    except httpx.ConnectError:
        st.error("Cannot reach the backend. Is it running?")
        st.code("uvicorn app.main:app --reload", language="bash")
        st.stop()

    total_chunks = sum(d["chunks"] for d in documents)
    col1, col2 = st.columns(2)
    col1.metric("Files", len(documents))
    col2.metric("Chunks", total_chunks)

    st.divider()

    if not documents:
        st.info("No documents yet. Upload your first PDF above.")
    else:
        for doc in documents:
            name = doc["source"]
            st.markdown(f"""
            <div class="doc-card">
                <div class="doc-name">📕 {name}</div>
                <div class="doc-meta">{doc['chunks']} chunks</div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("🗑️ Delete", key=f"del_{name}", use_container_width=True):
                httpx.delete(f"{API_URL}/documents/{quote(name, safe='')}", timeout=TIMEOUT)
                st.rerun()

# ---------------- chat ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.info("Try asking: **Summarize the document** or **What are the key points?**")

for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

        sources = message.get("sources", [])
        if sources:
            st.caption(f"{len(sources)} source(s)")
            for item in sources:
                with st.expander(f"{item['source']} - page {item['page']}"):
                    st.write(item["snippet"])

if st.session_state.messages:
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

question = st.chat_input("Ask about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.spinner("Thinking..."):
        response = httpx.post(
            f"{API_URL}/ask",
            json={"question": question},
            timeout=TIMEOUT,
        )

    sources = []
    if response.status_code == 200:
        body = response.json()
        content, sources = body["answer"], body["sources"]
    elif response.status_code == 409:
        content = "Upload a document first."
    elif response.status_code == 502:
        content = "The language model is unavailable. Please try again."
    else:
        content = api_error(response)

    st.session_state.messages.append(
        {"role": "assistant", "content": content, "sources": sources}
    )
    st.rerun()