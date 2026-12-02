# AI-Enabled Mining Co-Pilot

A cross-platform industrial AI assistant built with **Flutter**, **FastAPI**, **LangChain**, **Pinecone**, and **Pandas**. Designed for field engineers to query equipment downtime logs, inspect OEE telemetry, and run semantic search over technical PDF manuals with real-time token streaming.

![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B?logo=flutter&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG%20%2B%20Agents-1C3C3C)
![Pinecone](https://img.shields.io/badge/Pinecone-Serverless-000000)
![Pandas](https://img.shields.io/badge/Pandas-Tabular%20Q%26A-150458?logo=pandas&logoColor=white)

## Architecture

```mermaid
flowchart LR
    A[Flutter Mobile/Web App<br/>flutter_dotenv + ApiService] -->|Multipart PDF / SSE Stream| B[FastAPI Backend]
    B --> C{Query Router}
    C -->|Technical Manuals / PDFs| D[LangChain RAG<br/>Pinecone Serverless]
    C -->|Equipment / OEE / Downtime| E[LangChain Pandas Agent<br/>CSV Telemetry DataFrames]
    D -->|JSON-Encoded SSE Tokens| A
    E -->|JSON-Encoded SSE Tokens| A
```

## Key Engineering Highlights

* **Cross-Platform Reactive UI:** Dark-mode Flutter chat interface with progressive Markdown rendering, live streaming cursor, session history drawer, and multipart PDF ingestion.
* **JSON-Encoded SSE Streaming:** Streams tokens via `GET /session/{session_id}/stream` using `data: {"token": "..."}` payloads so Markdown headings, bullet lists, and code blocks survive line splitting intact.
* **Dual-Pipeline Query Routing:** Automatically routes unstructured document questions to namespace-scoped **Pinecone** vector search (with page citations) and structured OEE/downtime queries to a **LangChain Pandas** tool-calling agent.
* **Client-Side Config Security:** Injects API endpoints via `flutter_dotenv` with `.env` excluded from version control and `.env.example` templates provided for both services.

## Project Structure

```text
Mining-Co-Pilot/
├── backend/
│   ├── data/                    # Mining equipment & production CSV logs
│   ├── main.py                  # FastAPI server, SSE streaming, RAG & Pandas router
│   ├── requirements.txt         # Python dependencies
│   └── .env.example             # Backend environment template
├── frontend/
│   ├── lib/
│   │   ├── main.dart            # Reactive Flutter UI & session drawer
│   │   └── services/
│   │       └── api_service.dart # Dedicated async HTTP & SSE client
│   ├── pubspec.yaml
│   └── .env.example             # Frontend environment template
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Health check and AI/Pinecone/Pandas readiness status |
| `POST` | `/session` | Create a new chat session |
| `GET` | `/sessions` | List active chat sessions |
| `GET` | `/session/{session_id}` | Retrieve message history for a session |
| `GET` | `/session/{session_id}/stream` | Stream AI responses via SSE (`message`, optional `namespace`) |
| `POST` | `/upload` | Chunk, embed, and upsert a PDF into a Pinecone namespace |
| `GET` | `/doc/{doc_id}/search` | Run direct Pinecone similarity search with scores |

## Quickstart

### 1. Backend (FastAPI)

```bash
cd backend
cp .env.example .env   # Add GEMINI_API_KEY and PINECONE_API_KEY
pip install -r requirements.txt
python main.py
```

### 2. Frontend (Flutter)

```bash
cd frontend
cp .env.example .env   # Set API_BASE_URL (10.0.2.2:8000 for Android Emulator, 127.0.0.1:8000 for Web)
flutter pub get
flutter run
```
