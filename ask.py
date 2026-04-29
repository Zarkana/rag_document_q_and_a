# ask.py
from dotenv import load_dotenv
load_dotenv()

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

DB_DIR = "chroma_db"

PROMPT_TEMPLATE = """You are a helpful assistant answering questions based on the provided context.
If the answer isn't in the context, say so clearly. Cite which source the information came from when possible.

Context:
{context}

Question: {question}

Answer:"""

def main():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 4})

    llm = ChatAnthropic(model="claude-opus-4-7", max_tokens=1024)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    print("Document Q&A ready. Type 'quit' to exit.\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() in {"quit", "exit", ""}:
            break

        # Retrieve relevant chunks
        retrieved = retriever.invoke(question)
        context = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in retrieved
        )

        # Generate answer
        chain = prompt | llm
        response = chain.invoke({"context": context, "question": question})
        print(f"\nAnswer: {response.content}\n")
        print(f"(Used {len(retrieved)} sources)\n")

if __name__ == "__main__":
    main()