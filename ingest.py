# ingest.py
from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"

def load_documents():
    docs = []
    for path in DOCS_DIR.iterdir():
        if path.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
            print(f"Loaded: {path.name}")
        elif path.suffix.lower() in {".txt", ".md"}:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
            print(f"Loaded: {path.name}")
        else:
            print(f"Failed to load: {path.name}")
    return docs

def main():
    print("Loading documents...")
    documents = load_documents()
    if not documents:
        print("No documents found in docs/. Add some PDFs or .txt files.")
        return

    print(f"Splitting {len(documents)} documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print("Loading embedding model (first run downloads ~100MB)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Building vector store...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
    )
    print(f"Done. Vector DB saved to {DB_DIR}/")

if __name__ == "__main__":
    main()