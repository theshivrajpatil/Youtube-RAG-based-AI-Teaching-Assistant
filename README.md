# YouTube RAG Chatbot

An AI-powered Retrieval-Augmented Generation (RAG) application that lets users chat with any YouTube video. Simply paste a YouTube URL to generate AI-powered notes, ask questions, summarize videos, and interact with the content through natural language.

## Features

- Process any YouTube video using its URL
- AI-powered question answering
- Automatic video summarization
- Generate structured notes
- Multi-chat conversation history
- Search previous conversations
- Delete chat history
- Fast semantic search using FAISS
- Context-aware answers using Retrieval-Augmented Generation (RAG)

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| LLM | Ollama — `mistral:latest  ` |
| Embeddings | Ollama — `nomic-embed-text:latest` |
| Vector Database | FAISS |
| Framework | LangChain |
| Data Source | YouTube Transcript API, yt-dlp |

## Project Structure

```
YouTube-RAG-Chatbot/
├── app.py           # Streamlit UI
├── backend.py       # Video processing & FAISS creation
├── chat_engine.py   # RAG chain
├── requirements.txt
├── .gitignore
└── README.md
```

## Retrieval Evaluation (Measured Results)

Retrieval quality was measured offline with 12 golden questions over a sample
lecture transcript (`evaluation/sample_transcript.txt`). A retrieved chunk
counts as relevant when it contains the expected answer phrase for the
question. Chunking configurations were compared using
`sentence-transformers/all-MiniLM-L6-v2` embeddings (via fastembed) for the
offline benchmark; the app itself uses Ollama `nomic-embed-text` embeddings
with FAISS. Reproduce with `python evaluation/evaluate_retrieval.py`; raw
results are in `evaluation/retrieval_evaluation_results.json`.

| Chunk size | Overlap | Chunks | k | Recall@k | Precision@k | MRR |
|---|---|---|---|---|---|---|
| 500 | 100 | 9 | 3 | 1.00 | 0.42 | 0.94 |
| 500 | 100 | 9 | 5 | 1.00 | 0.25 | 0.94 |
| 1000 (app default) | 200 | 5 | 3 | 1.00 | 0.39 | 0.92 |
| 1000 (app default) | 200 | 5 | 5 | 1.00 | 0.23 | 0.92 |
| 1500 | 300 | 3 | 3 | 1.00 | 0.42 | 1.00 |
| 1500 | 300 | 3 | 5 | 1.00 | 0.25 | 1.00 |

Note: this is a small-sample offline benchmark (12 questions, one sample
transcript), so Recall@k saturates at 1.00. It verifies that the retrieval
pipeline finds the correct chunk for every golden question and lets chunking
settings be compared, but it is not a large-scale accuracy claim. A bigger
golden set across multiple real lecture transcripts is the next step.

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd RAG-based-AI-Teaching-Assistant
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install and pull Ollama models

Install [Ollama](https://ollama.com) and pull the required models:

```bash
ollama pull llama3.2:latest
ollama pull nomic-embed-text:latest
```

Make sure Ollama is running (default: `http://localhost:11434`).

Optional — set a custom Ollama URL in `.env`:

```
OLLAMA_BASE_URL=http://localhost:11434
```

### 3. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Usage

1. **Process a video** — Paste a YouTube URL in the sidebar and click **Process Video**.
2. **Ask questions** — Type questions in the chat input about the video content.
3. **Summarize** — Click **Summarize** in the sidebar for an AI-generated summary.
4. **Generate notes** — Click **Notes** for structured study notes.
5. **Manage history** — Previous chats appear in the sidebar. Search by title or delete old chats.

## How It Works

1. The app extracts the video transcript via the YouTube Transcript API (with yt-dlp fallback).
2. The transcript is split into chunks and embedded using Ollama `nomic-embed-text:latest`.
3. Embeddings are stored in a local FAISS vector index for fast semantic search.
4. When you ask a question, the most relevant chunks are retrieved and sent to Ollama `llama3.2:latest`.
5. The LLM generates a context-aware answer based on the retrieved transcript segments.

## Requirements

- Python 3.10+
- Ollama running locally with `llama3.2:latest` and `nomic-embed-text:latest`
- Internet connection for YouTube transcript fetching

> **Note:** If you previously indexed videos with a different embedding model, delete the `data/vectorstores/` folder and re-process those videos.

## License

MIT
