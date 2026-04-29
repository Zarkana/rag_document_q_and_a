# RAG Document Q&A

Ask natural-language questions about your own documents. Drop PDFs or text files into a folder, ingest them, and chat with Claude using answers grounded in the source material.

## How It Works

1. **Ingest**: Documents are split into chunks, embedded locally, and stored in a vector database.
2. **Retrieve**: Your question is embedded and matched against the most semantically similar chunks.
3. **Generate**: Claude answers using the retrieved chunks as context.

Embeddings run locally; only the final answer calls the Anthropic API.

## Repository Structure

```
rag-tutorial/
├── docs/              # Your source documents (PDF, TXT, MD)
├── chroma_db/         # Auto-generated vector database (gitignored)
├── .env               # Your Anthropic API key (gitignored)
├── ingest.py          # Loads documents into the vector database
├── ask.py             # Interactive Q&A chat loop
└── test_setup.py      # Verifies environment and dependencies
```

## Setup

Assumes Windows 11 + Git Bash. Adapt paths for other shells.

```bash
cd ~/Documents/Repos/ai-practice/rag-tutorial
python -m venv venv
source venv/Scripts/activate
pip install --upgrade pip
pip install anthropic langchain langchain-anthropic langchain-community langchain-chroma langchain-text-splitters chromadb sentence-transformers pypdf python-dotenv
```

Create a `.env` file with your [Anthropic API key](https://console.anthropic.com/settings/keys):

```
ANTHROPIC_API_KEY=your-key-here
```

Verify:

```bash
python test_setup.py
```

You should see `All good`.

**VS Code users:** **Ctrl+Shift+P** → **Python: Select Interpreter** → pick the **Workspace** entry (`./venv/Scripts/python.exe`) to silence Pylance warnings.

## Usage

**1. Add documents** to `docs/` (`.pdf`, `.txt`, or `.md`).

**2. Ingest:**

```bash
python ingest.py
```

First run downloads the embedding model (~100MB, cached afterward). Re-run only when documents change.

**3. Ask questions:**

```bash
python ask.py
```

Type your question at the prompt. Use specific terms from your documents, vague questions like "what is this about?" produce weak results because semantic search has nothing concrete to match. Type `quit` to exit.

**Re-ingesting after changes:**

```bash
rm -rf chroma_db
python ingest.py
```

## Tuning

The most impactful settings:

**`ingest.py`**, `chunk_size` (default 1000) controls how much text is stored per retrievable unit. Smaller is more precise but loses context; larger preserves context but dilutes relevance.

**`ask.py`**, `k` (default 4) controls how many chunks are retrieved per question. Lower is faster but risks missing info; higher adds noise. The `model` parameter can be swapped for `claude-sonnet-4-6` (faster/cheaper) or `claude-haiku-4-5-20251001` (fastest).

The `PROMPT_TEMPLATE` in `ask.py` controls how Claude uses the retrieved context, edit it to change response style or formatting.

## Troubleshooting

**`(Used 0 sources)` in answers.** Either the database is empty or your question is too vague. Confirm the database has content:

```bash
python -c "from langchain_chroma import Chroma; from langchain_community.embeddings import HuggingFaceEmbeddings; db = Chroma(persist_directory='chroma_db', embedding_function=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')); print('Documents in DB:', db._collection.count())"
```

Zero means ingestion didn't save. Re-run `python ingest.py` and check the output for "FAILED" lines.

**`ModuleNotFoundError`.** Pip installed in a different environment. Confirm the venv is active (`python -c "import sys; print(sys.executable)"` should point inside `venv/Scripts/`) and reinstall.

**Chroma errors after re-ingesting.** `rm -rf chroma_db` and re-run `ingest.py`.
