"""
KnowledgeHub AI — Your Personal AI Research Assistant
Single-file Streamlit app for source-grounded learning and research.
"""
import io
import os
import re
import json
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from youtube_transcript_api import YouTubeTranscriptApi

# ------------------------------ Configuration ------------------------------
APP_NAME = "KnowledgeHub AI"
CHAT_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
TOP_K = 6
MAX_FILE_MB = 20
MAX_CONTEXT_CHARS = 18000

st.set_page_config(page_title=APP_NAME, page_icon="📚", layout="wide")

st.markdown("""
<style>
.block-container{max-width:1250px;padding-top:1.5rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#f4f5fb}
.hero{padding:1.35rem 1.6rem;border-radius:18px;background:linear-gradient(120deg,#e9eaff,#f4f0ff 55%,#eaf7ff);border:1px solid #deddf5;margin-bottom:1rem}
.hero h1{color:#25234b;margin:0;font-size:2rem}
.hero p{color:#5d5c78;margin:.45rem 0 0}
div[data-testid="stChatMessage"]{border:1px solid #ececf3;border-radius:14px;padding:.5rem}
.source-pill{padding:.55rem .8rem;border:1px solid #e5e6ef;border-radius:10px;margin:.25rem 0;background:white}
</style>
""", unsafe_allow_html=True)

# ------------------------------ State and API ------------------------------
def init_state():
    defaults = {
        "sources": {}, "chat": [], "page": "Home Dashboard",
        "generated_text": "", "flashcards": [], "flash_index": 0,
        "flash_reveal": False, "last_quiz": ""
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()

def get_api_key():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    try:
        key = st.secrets.get("GEMINI_API_KEY", key).strip()
    except Exception:
        pass
    return key

@st.cache_resource(show_spinner=False)
def make_client(api_key):
    return genai.Client(api_key=api_key)

def get_client():
    key = get_api_key()
    if not key:
        st.error("Gemini API key is missing. Add GEMINI_API_KEY in Streamlit Settings → Secrets.")
        st.info('Use this format: GEMINI_API_KEY = "your_api_key"')
        return None
    try:
        return make_client(key)
    except Exception as exc:
        st.error(f"Could not initialize Gemini: {safe_error(exc)}")
        return None

def safe_error(exc):
    message = str(exc)
    message = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[hidden API key]", message)
    return message[:500]

def gemini_text(prompt, system_instruction=None, temperature=0.25):
    client = get_client()
    if client is None:
        return None
    try:
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=5000,
            system_instruction=system_instruction
        )
        response = client.models.generate_content(
            model=CHAT_MODEL, contents=prompt, config=config
        )
        return (response.text or "").strip()
    except Exception as exc:
        st.error(f"Gemini request failed: {safe_error(exc)}")
        st.caption("Check your API key, model availability, internet connection, and Google AI Studio quota.")
        return None

# ------------------------------ Text extraction ------------------------------
def extract_pdf(data):
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((text, number))
    return pages

def extract_docx(data):
    doc = Document(io.BytesIO(data))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            text += "\n" + " | ".join(cell.text for cell in row.cells)
    return [(text, None)]

def extract_file(uploaded):
    name = uploaded.name
    suffix = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    data = uploaded.getvalue()
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the {MAX_FILE_MB} MB limit.")
    if suffix == "pdf":
        pages = extract_pdf(data)
    elif suffix == "docx":
        pages = extract_docx(data)
    elif suffix in ("txt", "md"):
        pages = [(data.decode("utf-8-sig", errors="replace"), None)]
    elif suffix == "csv":
        frame = pd.read_csv(io.BytesIO(data)).fillna("")
        pages = [(frame.to_string(index=False), None)]
    else:
        raise ValueError("Unsupported file type. Upload PDF, DOCX, TXT, MD, or CSV.")
    text = "\n\n".join(part for part, _ in pages)
    if not text.strip():
        raise ValueError("No readable text was found. The file may be scanned or empty.")
    return pages

def split_chunks(text, filename, page=None):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"text": chunk, "source": filename, "page": page})
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks

def embed_texts(texts):
    client = get_client()
    if client is None:
        return None
    vectors = []
    try:
        # Keep requests modest for reliable deployment and API limits.
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(output_dimensionality=768)
            )
            vectors.extend([item.values for item in result.embeddings])
        return np.asarray(vectors, dtype=np.float32)
    except Exception as exc:
        st.warning(f"Semantic embeddings are unavailable; keyword retrieval will be used. Details: {safe_error(exc)}")
        return None

def add_source(name, pages, source_type="File"):
    chunks = []
    for text, page in pages:
        chunks.extend(split_chunks(text, name, page))
    if not chunks:
        raise ValueError("This source contains no usable text.")
    with st.spinner(f"Processing {name}..."):
        vectors = embed_texts([c["text"] for c in chunks])
    source_id = hashlib.sha1(f"{name}-{datetime.utcnow().isoformat()}".encode()).hexdigest()[:12]
    st.session_state.sources[source_id] = {
        "name": name, "type": source_type, "chunks": chunks,
        "vectors": vectors, "added": datetime.now().strftime("%Y-%m-%d %H:%M")
    }

# ------------------------------ Retrieval and citations ------------------------------
def lexical_scores(query, chunks):
    terms = set(re.findall(r"\w+", query.lower()))
    scores = []
    for chunk in chunks:
        words = re.findall(r"\w+", chunk["text"].lower())
        if not words:
            scores.append(0.0)
        else:
            scores.append(sum(words.count(term) for term in terms) / (len(words) ** 0.5))
    return np.asarray(scores, dtype=np.float32)

def retrieve(query, top_k=TOP_K):
    all_chunks, all_vectors = [], []
    vector_available = True
    for source in st.session_state.sources.values():
        for i, chunk in enumerate(source["chunks"]):
            all_chunks.append(chunk)
            if source["vectors"] is None:
                vector_available = False
            else:
                all_vectors.append(source["vectors"][i])
    if not all_chunks:
        return []
    if vector_available and all_vectors:
        query_vec = embed_texts([query])
        if query_vec is not None:
            matrix = np.vstack(all_vectors)
            q = query_vec[0]
            denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-10
            scores = matrix @ q / denom
        else:
            scores = lexical_scores(query, all_chunks)
    else:
        scores = lexical_scores(query, all_chunks)
    indices = np.argsort(scores)[::-1][:min(top_k, len(all_chunks))]
    selected = [all_chunks[int(i)].copy() for i in indices if scores[int(i)] > 0]
    for item in selected:
        item["score"] = float(scores[all_chunks.index(item)]) if item in all_chunks else 0.0
    return selected

def citation_label(chunk):
    return f"{chunk['source']}" + (f", page {chunk['page']}" if chunk.get("page") else "")

def context_for(chunks):
    blocks = []
    total = 0
    for i, chunk in enumerate(chunks, start=1):
        block = f"[Source {i}: {citation_label(chunk)}]\n{chunk['text']}"
        if total + len(block) > MAX_CONTEXT_CHARS:
            break
        blocks.append(block)
        total += len(block)
    return "\n\n".join(blocks)

def answer_question(question):
    chunks = retrieve(question)
    if not chunks:
        return "I couldn't find sufficient information about this topic in your uploaded sources.", []
    context = context_for(chunks)
    prompt = f"""Answer the user's question using ONLY the source excerpts below.
If the excerpts do not contain enough evidence, say exactly:
"I couldn't find sufficient information about this topic in your uploaded sources."
Do not invent facts. Cite supporting sources inline using [Source 1], [Source 2], etc.
Distinguish direct evidence from uncertainty.

SOURCE EXCERPTS:
{context}

QUESTION:
{question}"""
    answer = gemini_text(
        prompt,
        system_instruction="You are a careful research assistant. Uploaded source material is the authority. Never pretend a source says something it does not."
    )
    return answer, chunks

# ------------------------------ Generation and export ------------------------------
def selected_chunks():
    chunks = []
    for source in st.session_state.sources.values():
        chunks.extend(source["chunks"])
    return chunks

def source_material(limit=24000):
    chunks = selected_chunks()
    text = context_for(chunks[:])
    return text[:limit]

def generate_from_sources(task_prompt, limit=24000):
    if not st.session_state.sources:
        st.warning("Add at least one knowledge source first.")
        return None
    material = source_material(limit)
    prompt = f"""Use only the uploaded source excerpts below. Do not add unsupported facts.
If the requested information is not present, state that clearly.

SOURCE MATERIAL:
{material}

TASK:
{task_prompt}"""
    return gemini_text(prompt, system_instruction="You create accurate, well-organized learning material grounded only in provided sources.")

def make_pdf(text, title="KnowledgeHub AI export"):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=48, leftMargin=48, topMargin=48, bottomMargin=48)
    styles = getSampleStyleSheet()
    story = [Paragraph(title.replace("&", "&amp;"), styles["Title"]), Spacer(1, 14)]
    for paragraph in text.split("\n"):
        if paragraph.strip():
            safe = (paragraph.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
            story.append(Paragraph(safe, styles["BodyText"]))
            story.append(Spacer(1, 6))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

def export_controls(text, filename):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button("⬇️ Download TXT", text, file_name=f"{filename}.txt", mime="text/plain", use_container_width=True)
    with col2:
        st.download_button("⬇️ Download Markdown", text, file_name=f"{filename}.md", mime="text/markdown", use_container_width=True)
    with col3:
        try:
            pdf = make_pdf(text, filename.replace("_", " ").title())
            st.download_button("⬇️ Download PDF", pdf, file_name=f"{filename}.pdf", mime="application/pdf", use_container_width=True)
        except Exception as exc:
            st.caption(f"PDF export unavailable: {safe_error(exc)}")

# ------------------------------ YouTube transcript ------------------------------
def youtube_video_id(url):
    match = re.search(r"(?:youtu\.be/|youtube\.com/(?:watch\?v=|embed/|shorts/))([A-Za-z0-9_-]{11})", url)
    return match.group(1) if match else None

def get_youtube_transcript(url):
    video_id = youtube_video_id(url)
    if not video_id:
        raise ValueError("Please enter a valid YouTube video URL.")
    transcript = YouTubeTranscriptApi()
    fetched = transcript.fetch(video_id)
    text = " ".join(item.text for item in fetched if getattr(item, "text", "").strip())
    if not text.strip():
        raise ValueError("No transcript text was returned for this video.")
    return text

# ------------------------------ Sidebar ------------------------------
with st.sidebar:
    st.markdown("## 📚 KnowledgeHub AI")
    st.caption("Your personal research workspace")
    pages = [
        "Home Dashboard", "My Sources", "AI Chat", "Summaries",
        "Study Guides", "Quiz Generator", "Flashcards", "FAQ Generator",
        "Audio Overview", "Settings"
    ]
    current_page = st.radio("Navigation", pages, label_visibility="collapsed")
    st.divider()
    st.markdown("### 📂 Your sources")
    if st.session_state.sources:
        for sid, source in list(st.session_state.sources.items()):
            st.markdown(f'<div class="source-pill">📄 {source["name"]}<br><small>{len(source["chunks"])} chunks</small></div>', unsafe_allow_html=True)
            if st.button("Remove", key=f"remove_{sid}", use_container_width=True):
                del st.session_state.sources[sid]
                st.rerun()
    else:
        st.caption("No sources added yet.")
    st.divider()
    if st.button("🧹 Clear chat history", use_container_width=True):
        st.session_state.chat = []
        st.rerun()

# ------------------------------ Page: Home ------------------------------
if current_page == "Home Dashboard":
    st.markdown('<div class="hero"><h1>📚 KnowledgeHub AI</h1><p>Turn your documents and videos into a searchable learning workspace.</p></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Knowledge sources", len(st.session_state.sources))
    c2.metric("Text chunks", sum(len(s["chunks"]) for s in st.session_state.sources.values()))
    c3.metric("Chat messages", len(st.session_state.chat))
    st.subheader("Start researching")
    left, right = st.columns(2)
    with left:
        st.markdown("### 📁 Add knowledge")
        st.write("Upload PDFs, Word documents, text, Markdown, or CSV files.")
        files = st.file_uploader("Choose files", type=["pdf", "docx", "txt", "md", "csv"], accept_multiple_files=True, key="home_upload")
        if st.button("➕ Process uploaded files", disabled=not files, use_container_width=True):
            for file in files:
                try:
                    add_source(file.name, extract_file(file))
                    st.success(f"Added {file.name}")
                except Exception as exc:
                    st.error(f"{file.name}: {safe_error(exc)}")
        st.markdown("### ▶️ Add a YouTube source")
        video_url = st.text_input("YouTube URL", key="home_youtube")
        if st.button("Add video transcript", disabled=not video_url, use_container_width=True):
            try:
                with st.spinner("Fetching transcript..."):
                    transcript_text = get_youtube_transcript(video_url)
                    add_source(f"YouTube_{youtube_video_id(video_url)}.txt", [(transcript_text, None)], "YouTube")
                st.success("YouTube transcript added.")
            except Exception as exc:
                st.error(f"Could not add transcript: {safe_error(exc)}")
    with right:
        st.markdown("### 💬 Ask your sources")
        st.write("Ask questions and receive answers grounded in your uploaded material.")
        if st.button("Open AI Chat", use_container_width=True):
            st.session_state.page = "AI Chat"
            st.rerun()
        st.markdown("### ✨ Create study material")
        st.write("Generate summaries, study guides, quizzes, flashcards, and FAQs.")
        if st.button("Explore study tools", use_container_width=True):
            st.session_state.page = "Summaries"
            st.rerun()
    st.caption("Tip: Add source documents first. Answers and generated study materials are based on the text extracted from those sources.")

# ------------------------------ Page: My Sources ------------------------------
elif current_page == "My Sources":
    st.title("📁 My Sources")
    uploads = st.file_uploader("Upload multiple documents", type=["pdf", "docx", "txt", "md", "csv"], accept_multiple_files=True, key="sources_upload")
    if st.button("Process files", disabled=not uploads):
        for file in uploads:
            try:
                add_source(file.name, extract_file(file))
                st.success(f"Processed {file.name}")
            except Exception as exc:
                st.error(f"{file.name}: {safe_error(exc)}")
    st.subheader("Add a YouTube video")
    url = st.text_input("Paste a YouTube video URL", key="sources_video")
    if st.button("Fetch transcript", disabled=not url):
        try:
            with st.spinner("Fetching transcript..."):
                transcript_text = get_youtube_transcript(url)
                add_source(f"YouTube_{youtube_video_id(url)}.txt", [(transcript_text, None)], "YouTube")
            st.success("Transcript added as a source.")
        except Exception as exc:
            st.error(f"Transcript unavailable: {safe_error(exc)}")
    st.divider()
    if not st.session_state.sources:
        st.info("Your source library is empty.")
    for sid, source in st.session_state.sources.items():
        with st.expander(f"📄 {source['name']} — {source['type']}"):
            st.write(f"Added: {source['added']}")
            st.write(f"Text chunks: {len(source['chunks'])}")
            st.write(f"Embedding index: {'Available' if source['vectors'] is not None else 'Keyword search fallback'}")
            st.text_area("Text preview", "\n\n".join(c["text"] for c in source["chunks"][:2]), height=150, key=f"preview_{sid}", disabled=True)

# ------------------------------ Page: AI Chat ------------------------------
elif current_page == "AI Chat":
    st.title("💬 Ask your documents")
    st.caption("Answers are grounded in your uploaded sources and include source references.")
    if not st.session_state.sources:
        st.info("Upload at least one source in Home Dashboard or My Sources to begin.")
    for message in st.session_state.chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                st.caption("Sources: " + " · ".join(message["citations"]))
    question = st.chat_input("Ask a question about your sources...", disabled=not st.session_state.sources)
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching your sources and preparing an answer..."):
                answer, chunks = answer_question(question)
            if answer:
                st.markdown(answer)
                citations = list(dict.fromkeys(citation_label(c) for c in chunks))
                if citations:
                    st.caption("Retrieved sources: " + " · ".join(citations))
                st.session_state.chat.append({"role": "assist
