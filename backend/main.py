"""
Mining Co-Pilot — FastAPI Backend (Phase 2B)
============================================
Full AI stack wired:
- Google Gemini  — gemini-3.5-flash-lite (LLM) + gemini-embedding-001 (embeddings)
- Pinecone       — Serverless index (aws / us-east-1), dim=768, cosine
- LangChain RAG  — PDF chunking → Pinecone upsert → similarity search
- Pandas Q&A     — LangChain tool-calling agent over equipment + production CSVs
- SSE Protocol   — JSON-encoded tokens: data: {"token": "..."}\n\n
                     Terminator:          data: [DONE]\n\n

Routing logic:
  TABULAR_KEYWORDS  → Pandas agent over both CSVs
  otherwise         → Pinecone RAG (uses session-scoped namespace if a
                      PDF was uploaded in this session, else searches all)

Fallback: if any AI/Pinecone call raises, return a Markdown error message
  streamed through the same SSE channel — FastAPI never crashes.
"""

import asyncio
import io
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# ── Load .env before any LangChain import so API keys are available ─────────
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# ── LangChain / Gemini / Pinecone ───────────────────────────────────────────
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
log = logging.getLogger("copilot")

# ============================================================================
# Config
# ============================================================================

GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY", "")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
INDEX_NAME       = os.getenv("PINECONE_INDEX_NAME", "mining-copilot")
EMBED_DIM        = 768
EMBED_MODEL      = "gemini-embedding-001"
CHAT_MODEL       = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# CSV paths — check ../ (repo root) first, then backend/data/
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = Path(__file__).parent / "data"


def _resolve_csv(filename: str) -> Path:
    root_candidate = ROOT_DIR / filename
    return root_candidate if root_candidate.exists() else DATA_DIR / filename


CSV_EQUIPMENT = _resolve_csv("equipment_status_logs_rows.csv")
CSV_PRODUCTION = _resolve_csv("mines_production_data by date.csv")

# Keywords that route to the Pandas tabular agent
TABULAR_KEYWORDS = re.compile(
    r"\b(IMA\s+[A-Z]\d+|downtime|alert|shift|trip|tonnage|production|oee|"
    r"availability|performance|excavator|loader|hauler|conveyor|equipment|"
    r"utilization|idle|inactive|active|status|efficiency)\b",
    re.IGNORECASE,
)

# ============================================================================
# Startup — initialise singletons (best-effort; errors stay soft)
# ============================================================================

embeddings: Optional[GoogleGenerativeAIEmbeddings] = None
llm: Optional[ChatGoogleGenerativeAI]              = None
agent_llm: Optional[ChatGoogleGenerativeAI]        = None
pc: Optional[Pinecone]                             = None
pandas_agent = None


def _init_ai() -> None:
    """Initialise Gemini + Pinecone once at startup. Logs errors, never raises."""
    global embeddings, llm, agent_llm, pc, pandas_agent

    if not GEMINI_API_KEY:
        log.warning("GEMINI_API_KEY not set — AI features disabled.")
        return
    if not PINECONE_API_KEY:
        log.warning("PINECONE_API_KEY not set — vector search disabled.")
        return

    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBED_MODEL,
            google_api_key=GEMINI_API_KEY,
            output_dimensionality=EMBED_DIM,
        )
        # Omit `temperature` for models with fixed sampling defaults (e.g. flash-lite)
        llm_kwargs: Dict[str, Any] = {
            "model": CHAT_MODEL,
            "google_api_key": GEMINI_API_KEY,
            "max_retries": 1,
        }
        if "flash-lite" not in CHAT_MODEL:
            llm_kwargs["temperature"] = 0.2

        llm = ChatGoogleGenerativeAI(**llm_kwargs, streaming=True)
        agent_llm = ChatGoogleGenerativeAI(**llm_kwargs, streaming=False)
        log.info("Gemini LLM (%s) + Embeddings initialised ✓", CHAT_MODEL)
    except Exception as e:
        log.error("Gemini init failed: %s", e)
        return

    # ── Pinecone — auto-create serverless index if absent ───────────────────
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        existing = [idx.name for idx in pc.list_indexes()]
        if INDEX_NAME not in existing:
            log.info("Creating Pinecone index '%s' (dim=%d, metric=cosine) …", INDEX_NAME, EMBED_DIM)
            pc.create_index(
                name=INDEX_NAME,
                dimension=EMBED_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            for _ in range(30):
                desc = pc.describe_index(INDEX_NAME)
                if desc.status.get("ready", False):
                    break
                time.sleep(2)
        log.info("Pinecone index '%s' ready ✓", INDEX_NAME)
    except Exception as e:
        log.error("Pinecone init failed: %s", e)
        pc = None

    # ── Pandas DataFrames + tool-calling agent ──────────────────────────────
    try:
        dfs: List[pd.DataFrame] = []
        if CSV_EQUIPMENT.exists():
            df_eq = pd.read_csv(CSV_EQUIPMENT)
            dfs.append(df_eq)
            log.info("Loaded equipment CSV: %d rows ✓", len(df_eq))
        else:
            log.warning("Equipment CSV not found at %s", CSV_EQUIPMENT)

        if CSV_PRODUCTION.exists():
            df_pr = pd.read_csv(CSV_PRODUCTION)
            dfs.append(df_pr)
            log.info("Loaded production CSV: %d rows ✓", len(df_pr))
        else:
            log.warning("Production CSV not found at %s", CSV_PRODUCTION)

        if dfs and agent_llm:
            pandas_agent = create_pandas_dataframe_agent(
                agent_llm,
                dfs if len(dfs) > 1 else dfs[0],
                agent_type="tool-calling",
                verbose=True,
                allow_dangerous_code=True,
                max_iterations=8,
                max_execution_time=30,
                agent_executor_kwargs={"handle_parsing_errors": True},
            )
            log.info("Pandas tool-calling agent initialised over %d DataFrame(s) ✓", len(dfs))
    except Exception as e:
        log.error("Pandas agent init failed: %s", e)


_init_ai()

# ============================================================================
# FastAPI app
# ============================================================================

app = FastAPI(
    title="Mining Co-Pilot Backend API",
    description="Phase 2B — LangChain RAG + Pandas Q&A + Gemini streaming.",
    version="0.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Pydantic Models
# ============================================================================

class SessionCreateResponse(BaseModel):
    session_id: str
    title: str
    created_at: str

class SessionListItem(BaseModel):
    session_id: str
    title: str
    created_at: str

class ChatMessage(BaseModel):
    id: str
    role: str
    content: str
    timestamp: str

class MessageRequest(BaseModel):
    message: str = Field(..., min_length=1)

class MessageResponse(BaseModel):
    id: str
    session_id: str
    role: str = "assistant"
    content: str
    timestamp: str

class UploadResponse(BaseModel):
    status: str
    filename: str
    namespace: str
    doc_id: str
    file_size_bytes: int
    chunk_count: int
    message: str

class SearchResultItem(BaseModel):
    chunk_id: str
    content: str
    score: float
    metadata: Dict[str, str]

class SearchResponse(BaseModel):
    doc_id: str
    query: str
    results: List[SearchResultItem]

# ============================================================================
# In-Memory Session Store
# ============================================================================

# session_id → { title, created_at, messages[], namespace (optional) }
sessions: Dict[str, Dict] = {
    "session-demo-001": {
        "title": "Equipment Failure Analysis",
        "created_at": datetime.utcnow().isoformat(),
        "namespace": None,
        "messages": [
            {
                "id": str(uuid.uuid4()),
                "role": "user",
                "content": "What caused the unplanned downtime on Excavator IMA E06 on Sept 17?",
                "timestamp": datetime.utcnow().isoformat(),
            },
            {
                "id": str(uuid.uuid4()),
                "role": "assistant",
                "content": (
                    "### Incident Summary for **IMA E06**\n\n"
                    "- **Date:** 2025-09-17\n"
                    "- **Status:** `INACTIVE` (Downtime: 2 mins)\n"
                    "- **Alert Flag:** Yes\n"
                    "- **Primary Root Cause:** Corner folding & tea bag splicing issue on wheel assembly.\n\n"
                    "> **Recommendation:** Inspect pneumatic tension sensors before shift change."
                ),
                "timestamp": datetime.utcnow().isoformat(),
            },
        ],
    }
}

# doc_id → namespace  (for GET /doc/{doc_id}/search)
doc_registry: Dict[str, str] = {}

# ============================================================================
# SSE helpers
# ============================================================================

def _sse(token: str) -> str:
    """Encode a Markdown token as a JSON SSE event that preserves newlines."""
    return f"data: {json.dumps({'token': token})}\n\n"

_SSE_DONE = "data: [DONE]\n\n"


async def _sse_error(msg: str) -> AsyncGenerator[str, None]:
    """Yield a friendly Markdown error through the SSE channel."""
    yield _sse(f"\n\n> ⚠️ **Co-Pilot error:** {msg}\n\n"
               f"*Please retry, or check backend logs for details.*")
    yield _SSE_DONE


def _normalize_output(raw: Any) -> str:
    """Convert LangChain agent output (str or list of content blocks) to str."""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(raw)


# ============================================================================
# RAG & Pandas helpers
# ============================================================================

SYSTEM_PROMPT = """You are Mining Co-Pilot, an expert industrial AI assistant for
mine operations, equipment health monitoring, and OEE analytics.
Answer concisely and always use Markdown formatting (headings, bullet lists,
bold key figures, code blocks for JSON/data). Cite document sources and page
numbers when available. If you are unsure, say so clearly."""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human",
     "Use the following document excerpts to answer the question.\n\n"
     "--- CONTEXT ---\n{context}\n--- END CONTEXT ---\n\n"
     "Question: {question}"),
])

PANDAS_SYSTEM = (
    "You are Mining Co-Pilot. Use Python/Pandas on the provided DataFrames "
    "(df1 = equipment status logs, df2 = mines production data) to compute the "
    "exact answer in as few steps as possible. "
    "Note: in df1, downtime corresponds to status == 'INACTIVE' (exclude reason == '-' "
    "when listing downtime reasons). Return a concise Markdown answer with key figures bolded."
)


async def _stream_rag(query: str, namespace: Optional[str]) -> AsyncGenerator[str, None]:
    """
    Retrieves top-4 Pinecone chunks (namespace-scoped if set, else index-wide),
    builds a context-stuffed prompt, and streams Gemini tokens as SSE events.
    """
    if embeddings is None or llm is None or pc is None:
        async for chunk in _sse_error("AI backend not initialised (missing API keys)."):
            yield chunk
        return

    try:
        vs_kwargs: Dict[str, Any] = {"index_name": INDEX_NAME, "embedding": embeddings}
        if namespace:
            vs_kwargs["namespace"] = namespace

        vs = PineconeVectorStore(**vs_kwargs)
        docs = vs.similarity_search(query, k=4)

        if docs:
            context = "\n\n".join(
                f"[Source: {d.metadata.get('source', 'unknown')}, "
                f"Page: {d.metadata.get('page', '?')}]\n{d.page_content}"
                for d in docs
            )
        else:
            context = "No relevant document chunks found in the vector store."

        chain = RAG_PROMPT | llm | StrOutputParser()
        async for chunk in chain.astream({"context": context, "question": query}):
            yield _sse(chunk)

        if docs:
            sources = ", ".join(
                sorted({f"p.{d.metadata.get('page', '?')}" for d in docs})
            )
            yield _sse(f"\n\n---\n*📄 Sources: {sources}*")

        yield _SSE_DONE

    except Exception as e:
        log.exception("RAG stream error")
        async for chunk in _sse_error(str(e)):
            yield chunk


async def _stream_pandas(query: str) -> AsyncGenerator[str, None]:
    """
    Runs the LangChain Pandas tool-calling agent in a thread pool and
    streams the final Markdown answer back as SSE tokens.
    """
    if pandas_agent is None:
        if agent_llm is None:
            async for chunk in _sse_error("AI backend not initialised."):
                yield chunk
        else:
            async for chunk in _sse_error(
                "CSV data files not found. Place `equipment_status_logs_rows.csv` "
                "and `mines_production_data by date.csv` in `backend/data/` and restart."
            ):
                yield chunk
        return

    try:
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: pandas_agent.invoke({
                "input": f"{PANDAS_SYSTEM}\n\nUser question: {query}"
            }),
        )
        result = _normalize_output(response.get("output", ""))

        CHUNK_SIZE = 80
        for i in range(0, len(result), CHUNK_SIZE):
            yield _sse(result[i : i + CHUNK_SIZE])
            await asyncio.sleep(0.02)

        yield _SSE_DONE

    except Exception as e:
        log.exception("Pandas agent error")
        async for chunk in _sse_error(str(e)):
            yield chunk


def _route(query: str) -> str:
    """Returns 'tabular' or 'rag' based on keyword matching."""
    return "tabular" if TABULAR_KEYWORDS.search(query) else "rag"


async def _stream_response(
    query: str, namespace: Optional[str]
) -> AsyncGenerator[str, None]:
    """Top-level router: decides tabular vs RAG and delegates."""
    route = _route(query)
    log.info("Query route: %s | namespace: %s | query: %.80s", route, namespace, query)

    if route == "tabular":
        async for chunk in _stream_pandas(query):
            yield chunk
    else:
        async for chunk in _stream_rag(query, namespace):
            yield chunk


# ============================================================================
# Session persistence wrapper (accumulates tokens, writes on [DONE])
# ============================================================================

async def _persisted_stream(
    session: Dict, query: str, namespace: Optional[str]
) -> AsyncGenerator[str, None]:
    parts: List[str] = []
    async for event in _stream_response(query, namespace):
        if event == _SSE_DONE:
            session["messages"].append({
                "id": str(uuid.uuid4()),
                "role": "assistant",
                "content": "".join(parts),
                "timestamp": datetime.utcnow().isoformat(),
            })
        else:
            try:
                token = json.loads(event[6:])["token"]
                parts.append(token)
            except Exception:
                pass
        yield event


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "service": "Mining Co-Pilot Backend",
        "version": "0.3.0",
        "model": CHAT_MODEL,
        "ai_ready": llm is not None,
        "pinecone_ready": pc is not None,
        "pandas_ready": pandas_agent is not None,
    }


# ── Sessions ─────────────────────────────────────────────────────────────────

@app.post("/session", response_model=SessionCreateResponse, status_code=201)
def create_session():
    sid = f"session-{uuid.uuid4().hex[:8]}"
    now = datetime.utcnow().isoformat()
    sessions[sid] = {
        "title": f"New Chat #{len(sessions) + 1}",
        "created_at": now,
        "namespace": None,
        "messages": [],
    }
    return SessionCreateResponse(session_id=sid, title=sessions[sid]["title"], created_at=now)


@app.get("/sessions", response_model=List[SessionListItem])
def list_sessions():
    items = [
        SessionListItem(session_id=sid, title=d["title"], created_at=d["created_at"])
        for sid, d in sessions.items()
    ]
    items.sort(key=lambda x: x.created_at, reverse=True)
    return items


@app.get("/session/{session_id}", response_model=List[ChatMessage])
def get_session_history(session_id: str):
    s = sessions.get(session_id)
    if not s:
        raise HTTPException(404, "Session not found")
    return s["messages"]


# ── Chat: plain JSON fallback ─────────────────────────────────────────────────

@app.post("/session/{session_id}/message", response_model=MessageResponse)
def post_message(session_id: str, payload: MessageRequest):
    """Non-streaming fallback endpoint."""
    s = sessions.setdefault(session_id, {
        "title": payload.message[:30] + "...",
        "created_at": datetime.utcnow().isoformat(),
        "namespace": None,
        "messages": [],
    })
    now = datetime.utcnow().isoformat()
    s["messages"].append({"id": str(uuid.uuid4()), "role": "user",
                           "content": payload.message, "timestamp": now})
    content = (
        "### Co-Pilot (non-streaming fallback)\n\n"
        f"Query received: **\"{payload.message}\"**\n\n"
        "Use the SSE `/stream` endpoint for real AI responses."
    )
    aid = str(uuid.uuid4())
    s["messages"].append({"id": aid, "role": "assistant", "content": content, "timestamp": now})
    return MessageResponse(id=aid, session_id=session_id, role="assistant",
                           content=content, timestamp=now)


# ── Chat: SSE Streaming ───────────────────────────────────────────────────────

@app.get("/session/{session_id}/stream")
async def stream_message(
    session_id: str,
    message: str = Query(..., min_length=1),
    namespace: Optional[str] = Query(None, description="Pinecone namespace from uploaded PDF"),
):
    """
    SSE streaming endpoint.

    SSE Protocol (JSON-encoded to preserve Markdown newlines):
      Token event : data: {"token": "<text>"}\\n\\n
      End signal  : data: [DONE]\\n\\n

    Flutter decodes each event: jsonDecode(payload)['token']
    """
    s = sessions.setdefault(session_id, {
        "title": message[:30] + "...",
        "created_at": datetime.utcnow().isoformat(),
        "namespace": None,
        "messages": [],
    })
    now = datetime.utcnow().isoformat()
    s["messages"].append({"id": str(uuid.uuid4()), "role": "user",
                           "content": message, "timestamp": now})

    active_ns = namespace or s.get("namespace")

    return StreamingResponse(
        _persisted_stream(s, message, active_ns),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Document Upload + PDF RAG Ingestion ──────────────────────────────────────

@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    session_id: Optional[str] = Query(None, description="Bind uploaded namespace to this session"),
):
    """
    Accepts a PDF, chunks it, embeds with Gemini, upserts to Pinecone.
    Returns namespace + doc_id so Flutter can pass them on subsequent queries.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files (.pdf) are supported.")

    content = await file.read()
    file_size = len(content)
    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    namespace = f"ns_{uuid.uuid4().hex[:8]}"

    if embeddings is None or pc is None:
        log.warning("Upload: AI not ready — returning stub (no vectorisation).")
        if session_id and session_id in sessions:
            sessions[session_id]["namespace"] = namespace
        doc_registry[doc_id] = namespace
        return UploadResponse(
            status="staged",
            filename=file.filename,
            namespace=namespace,
            doc_id=doc_id,
            file_size_bytes=file_size,
            chunk_count=0,
            message=(
                f"⚠️ AI backend not initialised — `{file.filename}` received "
                f"({file_size // 1024} KB) but not vectorised. Check API keys."
            ),
        )

    try:
        reader = PdfReader(io.BytesIO(content))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", " ", ""]
        )
        texts, metadatas = [], []
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if not page_text.strip():
                continue
            chunks = splitter.split_text(page_text)
            for chunk in chunks:
                texts.append(chunk)
                metadatas.append({
                    "source": file.filename,
                    "page": str(page_num),
                    "doc_id": doc_id,
                })

        if not texts:
            raise ValueError("Could not extract any text from the PDF.")

        log.info("Upserting %d chunks into namespace '%s' …", len(texts), namespace)
        PineconeVectorStore.from_texts(
            texts,
            embeddings,
            metadatas=metadatas,
            index_name=INDEX_NAME,
            namespace=namespace,
        )

        if session_id and session_id in sessions:
            sessions[session_id]["namespace"] = namespace
        doc_registry[doc_id] = namespace

        return UploadResponse(
            status="success",
            filename=file.filename,
            namespace=namespace,
            doc_id=doc_id,
            file_size_bytes=file_size,
            chunk_count=len(texts),
            message=(
                f"✅ `{file.filename}` ingested: **{len(texts)} chunks** embedded "
                f"and upserted into Pinecone namespace `{namespace}`. "
                f"Follow-up questions will search this document automatically."
            ),
        )

    except Exception as e:
        log.exception("Upload vectorisation failed")
        raise HTTPException(500, f"Vectorisation failed: {e}")


# ── Semantic Search ───────────────────────────────────────────────────────────

@app.get("/doc/{doc_id}/search", response_model=SearchResponse)
def semantic_search(doc_id: str, query: str = Query(..., min_length=1)):
    """Real Pinecone similarity_search_with_score over a specific doc's namespace."""
    if embeddings is None or pc is None:
        raise HTTPException(503, "AI backend not initialised.")

    namespace = doc_registry.get(doc_id)
    if not namespace:
        raise HTTPException(404, f"doc_id '{doc_id}' not found — upload it first.")

    try:
        vs = PineconeVectorStore(
            index_name=INDEX_NAME, embedding=embeddings, namespace=namespace
        )
        hits = vs.similarity_search_with_score(query, k=5)
        results = [
            SearchResultItem(
                chunk_id=f"{doc_id}_chunk_{i:02d}",
                content=doc.page_content,
                score=round(float(score), 4),
                metadata={k: str(v) for k, v in doc.metadata.items()},
            )
            for i, (doc, score) in enumerate(hits, 1)
        ]
        return SearchResponse(doc_id=doc_id, query=query, results=results)

    except Exception as e:
        log.exception("Semantic search failed")
        raise HTTPException(500, f"Search failed: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)