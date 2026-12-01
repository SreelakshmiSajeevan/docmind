# DocMind: RAG Document Assistant (Flutter + LangChain + LangGraph)

DocMind is a mobile app for chatting with your own documents. You upload PDFs, Word files or
notes, or scan a paper page with the camera. Then you ask questions and get answers that are
**grounded in your files, with citations** you can tap to see the source passage.

The project covers the full AI stack in one codebase:

| Area | What is used | Where |
|---|---|---|
| **RAG** | Document chunking, embeddings, semantic/vector search, hybrid BM25 + vector retrieval, grounded Q&A with citations | [`backend/app/rag`](backend/app/rag), [`backend/app/chains`](backend/app/chains) |
| **LangChain** | Document loaders, text splitters, prompt templates, LCEL chains, a custom `BaseRetriever` | [`loaders.py`](backend/app/rag/loaders.py), [`retriever.py`](backend/app/rag/retriever.py), [`prompts.py`](backend/app/chains/prompts.py), [`chains.py`](backend/app/chains/chains.py) |
| **LangGraph** | Stateful multi-step workflow: routing, query rewriting, relevance grading, retry, per-thread memory | [`workflow.py`](backend/app/graph/workflow.py) |
| **LLM APIs** | OpenAI and Google Gemini behind one interface, switchable per request | [`providers.py`](backend/app/llm/providers.py) |
| **Firebase AI Logic** | Gemini called directly from Flutter: "direct" mode and offline fallback | [`firebase_ai_service.dart`](app/lib/core/ai/firebase_ai_service.dart) |
| **Google ML Kit** | On-device OCR (text recognition) and language identification for scanned pages | [`ocr_service.dart`](app/lib/core/ml/ocr_service.dart) |
| **TensorFlow Lite** | Custom on-device intent classifier (trained here, about 10 KB) that pre-routes questions | [`train_intent_classifier.py`](backend/ml/train_intent_classifier.py), [`intent_classifier.dart`](app/lib/core/ml/intent_classifier.dart) |
| **AI assistant UX** | Streaming answers (SSE), citation chips, live pipeline steps, conversation threads | [`app/lib/features/chat`](app/lib/features/chat) |

---

## Architecture

```mermaid
flowchart LR
  subgraph Flutter app
    UI[Chat & Documents UI<br/>Riverpod]
    OCR[ML Kit OCR<br/>+ language ID]
    TFL[TFLite intent<br/>classifier]
    FB[Firebase AI Logic<br/>Gemini]
  end

  subgraph FastAPI backend
    ING[Ingestion<br/>load → clean → chunk → embed]
    VS[(Chroma<br/>cosine vectors)]
    BM[BM25 index]
    G[LangGraph agent]
    LLM[OpenAI / Gemini<br/>via LangChain]
  end

  OCR -- scanned text --> ING
  UI -- upload PDF/DOCX/TXT/MD --> ING
  ING --> VS & BM
  UI -- question + intent hint --> G
  TFL -. intent hint .-> UI
  G -- hybrid retrieval --> VS & BM
  G <--> LLM
  G -- SSE: route, steps, tokens, citations --> UI
  UI -. offline / direct mode .-> FB
```

### The LangGraph workflow

```mermaid
flowchart TD
  START((start)) --> route
  route -- rag --> rewrite --> retrieve --> grade
  route -- summarize --> summarize_map --> summarize --> END((end))
  route -- chat --> chat --> END
  grade -- relevant chunks --> generate --> END
  grade -- none, first try --> expand_query --> retrieve
  grade -- none, after retry --> no_answer --> END
```

| Node | What it does |
|---|---|
| `route` | Uses the app's **on-device TFLite intent** when its confidence is ≥ 0.85, so no LLM call is needed. Otherwise an LLM router chain decides between `rag`, `summarize` and `chat`. |
| `rewrite` | Turns follow-up questions ("and for teams?") into standalone search queries, using the conversation history. |
| `retrieve` | Hybrid search: vector similarity plus BM25 keyword search, merged with **reciprocal rank fusion**. Can be limited to the documents selected in the app. |
| `grade` | An LLM checks which retrieved chunks are actually relevant (corrective RAG), which cuts down on made-up answers. |
| `expand_query` | If nothing relevant was found, rewrites the query once with synonyms and formal wording, then retries. |
| `generate` | Answers **only** from the context, cites passages as `[n]`, and says "not found" when the context doesn't contain the answer. |
| `summarize_*` | Map-reduce summary: summarises document sections in parallel, then combines them. |

Conversation state is checkpointed per `thread_id` (`MemorySaver`). A single thread can switch
between OpenAI and Gemini and keep its memory.

### RAG pipeline details

* **Loading:** LangChain `PyPDFLoader`, `Docx2txtLoader` and `TextLoader`. Page numbers are kept
  for citations.
* **Cleaning:** re-joins words hyphenated across lines and normalises whitespace, while keeping
  paragraph breaks.
* **Chunking:** `RecursiveCharacterTextSplitter` tries headings first, then paragraphs, sentences
  and words. Default: 1000 characters with 150 overlap.
* **Chunk ids are content hashes,** so re-uploading the same text does nothing and repeated
  headers or footers are embedded only once.
* **Embeddings:** OpenAI `text-embedding-3-small` or Gemini `gemini-embedding-001`, embedded in
  batches.
* **Vector store:** Chroma with cosine distance, filterable by document id.
* **Grounded answers:** each passage is labelled with its source and page; the model is told to
  cite every claim, and the API returns only the citations the answer actually uses.

---

## Project structure

```
docmind/
├── backend/                     Python · FastAPI · LangChain · LangGraph
│   ├── app/
│   │   ├── main.py              REST + SSE endpoints
│   │   ├── llm/providers.py     OpenAI / Gemini chat + embedding factories
│   │   ├── rag/                 loaders, chunking, vector index, hybrid retriever, ingest
│   │   ├── chains/              prompt templates + LCEL chains
│   │   └── graph/               LangGraph workflow + stream runner
│   ├── ml/train_intent_classifier.py   trains the TFLite model shipped in the app
│   ├── eval/                    sample corpus, question set, metrics script
│   └── tests/                   pytest (runs offline with fake LLM/embeddings)
└── app/                         Flutter · Riverpod
    ├── assets/models/           intent_classifier.tflite + vocab
    └── lib/
        ├── core/ai/             Firebase AI Logic (Gemini)
        ├── core/ml/             TFLite classifier, ML Kit OCR + language ID
        ├── core/network/        API client + SSE decoder
        └── features/            chat · documents · settings
```

---

## Running it

### 1. Backend

Requires **Python 3.10+**. On macOS, `python3` is often the system 3.9, which is too old. The
easiest fix is [uv](https://docs.astral.sh/uv/), which downloads the right Python for you:

```bash
brew install uv
cd backend
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env          # then add OPENAI_API_KEY and/or GOOGLE_API_KEY
uvicorn app.main:app --host 0.0.0.0 --port 8100 --reload
```

The server also starts without keys. `/api/health` (and the app's Settings screen) then reports
which key is missing.

Interactive API docs are at http://localhost:8100/docs.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Configured providers, document and chunk counts |
| `POST` | `/api/documents` | Upload PDF / DOCX / TXT / MD (multipart) |
| `POST` | `/api/documents/text` | Index text captured on device (OCR) |
| `GET` | `/api/documents` | List documents |
| `DELETE` | `/api/documents/{id}` | Delete a document and its vectors |
| `POST` | `/api/chat/stream` | Server-Sent Events: `route`, `step`, `token`, `citations`, `done` |
| `POST` | `/api/chat` | Same answer, not streamed |

### 2. Flutter app

```bash
cd app
flutter pub get
flutter run
```

* Android emulator: the default backend URL `http://10.0.2.2:8100` already points at your machine.
* iOS simulator: uses `http://localhost:8100`.
* Physical phone: set your computer's LAN IP in **Settings**.

**Optional: Firebase AI Logic.** Without it the app still works; only the "Gemini direct" mode and
the offline fallback are turned off.

```bash
dart pub global activate flutterfire_cli
flutterfire configure        # replaces lib/firebase_options.dart
```

Then enable **Firebase AI Logic** (Gemini Developer API) in the Firebase console.

### 3. Tests and evaluation

```bash
cd backend && pytest -q                    # 14 tests, no API keys needed
python -m eval.run_eval                     # hit@k and MRR: keyword vs semantic vs hybrid
python -m eval.run_eval --answers           # + end-to-end answer accuracy and citation rate
cd ../app && flutter analyze && flutter test
```

The graph tests use a scripted `FakeListChatModel`. They check routing, the on-device hint
shortcut, the retry-then-"not found" path, follow-up rewriting from memory, and that streaming
sends each token once.

### 4. Retrain the on-device model (optional)

```bash
cd backend
pip install -r ml/requirements.txt
python ml/train_intent_classifier.py      # writes app/assets/models/*
```

The model is an Embedding, average pooling and dense softmax network with dynamic-range
quantisation, about 10 KB. Its tokenizer is implemented the same way in Python and Dart (and
unit-tested in Dart).

---

## Configuration

Set these in `backend/.env`:

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `gemini`; the app can override it per request |
| `EMBEDDING_PROVIDER` | `openai` | `openai`, `gemini`, or `fake` (offline tests and demo) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters |
| `RETRIEVAL_K` | `6` | Chunks given to the LLM after fusion |
| `INTENT_HINT_THRESHOLD` | `0.85` | Minimum TFLite confidence before the LLM router is skipped |

If you change the embedding provider, re-index your documents (delete `backend/data/`), because
vectors from different models can't be mixed.

## License

MIT
