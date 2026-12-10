"""Phase 0 playground: the whole RAG loop in one file.

This file is for learning, not production. Everything lives in memory and nothing
is saved, so you can watch each RAG step and change it freely.

    1. LOAD      file -> list of Documents (text + metadata like page number)
    2. CHUNK     big Documents -> small overlapping chunks
    3. EMBED     each chunk -> vector of 768 numbers (Ollama, nomic-embed-text)
    4. RETRIEVE  question -> vector -> the top-k most similar chunk vectors
    5. GENERATE  prompt = instructions + retrieved chunks + question -> Gemini

Usage:
    uv run python playground/rag_basics.py playground/sample_docs/aurora_x2_manual.md
    uv run python playground/rag_basics.py my.pdf -q "What is X?" --top-k 3
    uv run python playground/rag_basics.py my.pdf --retrieve-only   # no LLM call

Phases 1-5 turn each step into a "real" component:
  in-memory numpy matrix -> PostgreSQL + pgvector, script -> FastAPI, etc.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pymupdf
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# nomic-embed-text was trained with *task prefixes*. The model was taught to place
# "a document that answers X" close to "a query asking X" only when the texts carry
# these prefixes. Leaving them out quietly hurts retrieval quality.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


# ---------------------------------------------------------------------------
# 1. LOAD
# ---------------------------------------------------------------------------
def load_file(path: Path) -> list[Document]:
    """Turn a file into LangChain Documents: `page_content` (text) + `metadata` (dict).

    The metadata (source + page) is what makes citations possible later. Once text
    is chunked, the metadata is the only record of where it came from.
    """
    if path.suffix.lower() == ".pdf":
        # One Document per page, so every chunk knows which page it came from.
        # (We call pymupdf directly instead of LangChain's PyMuPDFLoader, because
        # the `langchain-community` package that ships it is being sunset.)
        with pymupdf.open(path) as pdf:
            return [
                Document(
                    page_content=page.get_text(),
                    metadata={"source": path.name, "page": i + 1},  # 1-based, for humans
                )
                for i, page in enumerate(pdf)
                if page.get_text().strip()  # skip blank / image-only pages
            ]
    if path.suffix.lower() in {".md", ".txt"}:
        # Markdown has no pages: the whole file is one Document.
        return [Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})]
    raise ValueError(f"Unsupported file type: {path.suffix} (use .pdf, .md or .txt)")


# ---------------------------------------------------------------------------
# 2. CHUNK
# ---------------------------------------------------------------------------
def chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split Documents into chunks of ~chunk_size characters (not tokens!).

    Why chunk at all?
      - An embedding is a *summary* of its text. Embed a whole 30-page PDF and
        you get one blurry vector that matches everything a little.
      - Small chunks give precise vectors, and precise matches.
      - Too small, though, and a chunk loses the context needed to answer.
    Why overlap? So a sentence cut at a boundary still appears whole in one chunk.

    "Recursive" means it tries to split on paragraphs first ("\\n\\n"), then lines,
    then spaces, so chunks break at natural boundaries where possible.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)  # metadata is copied to every chunk
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
    return chunks


# ---------------------------------------------------------------------------
# 3. EMBED
# ---------------------------------------------------------------------------
def embed_chunks(embedder: OllamaEmbeddings, chunks: list[Document]) -> np.ndarray:
    """Return a (num_chunks x 768) matrix, one row per chunk.

    Rows are normalized to length 1. For unit vectors, cosine similarity is just
    a dot product, so "search" becomes a single matrix multiplication. pgvector's
    `<=>` operator computes the same thing (as a distance) in Phase 1.
    """
    texts = [DOC_PREFIX + c.page_content for c in chunks]
    vectors = np.array(embedder.embed_documents(texts), dtype=np.float32)  # batch call
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 4. RETRIEVE
# ---------------------------------------------------------------------------
def retrieve(
    embedder: OllamaEmbeddings,
    question: str,
    chunks: list[Document],
    matrix: np.ndarray,
    top_k: int,
) -> list[tuple[Document, float]]:
    """Embed the question the same way, then rank chunks by cosine similarity."""
    q = np.array(embedder.embed_query(QUERY_PREFIX + question), dtype=np.float32)
    q /= np.linalg.norm(q)
    scores = matrix @ q  # one similarity score per chunk, in [-1, 1]
    best = np.argsort(scores)[::-1][:top_k]  # indexes of the highest scores
    return [(chunks[i], float(scores[i])) for i in best]


# ---------------------------------------------------------------------------
# 5. GENERATE
# ---------------------------------------------------------------------------
# The system prompt is the main anti-hallucination tool in Phase 0. Phase 2
# backs it up with structured output, and Phase 5 with a relevance grader.
SYSTEM_PROMPT = """You answer questions using ONLY the numbered context passages below.
- Cite every claim with its passage number, like [1] or [2][3].
- If the context does not contain the answer, reply exactly: \
"I could not find this in the provided documents."
- Never use outside knowledge.

Context:
{context}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])


def format_context(results: list[tuple[Document, float]]) -> str:
    """Number each chunk so the LLM can cite [n], and we can map [n] back to file/page."""
    blocks = []
    for n, (doc, _score) in enumerate(results, start=1):
        blocks.append(f"[{n}] ({cite_label(doc)})\n{doc.page_content}")
    return "\n\n".join(blocks)


def cite_label(doc: Document) -> str:
    page = doc.metadata.get("page")
    return f"{doc.metadata['source']}, p.{page}" if page else doc.metadata["source"]


def build_chain(model: str):
    """LCEL ("LangChain Expression Language"): components joined with `|`.

    prompt | llm | parser reads as: fill the template -> call Gemini -> pull out
    the text. Every piece is a "Runnable" with .invoke() / .stream() / .batch(),
    which is why Phase 4 gets streaming almost for free.
    """
    llm = ChatGoogleGenerativeAI(model=model, temperature=0)  # 0 = less creative, more factual
    return PROMPT | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def answer(question: str, args: argparse.Namespace, embedder, chunks, matrix, chain) -> None:
    t0 = time.perf_counter()
    results = retrieve(embedder, question, chunks, matrix, args.top_k)
    t_retrieve = time.perf_counter() - t0

    # ALWAYS look at what was retrieved. Most bad RAG answers are retrieval
    # problems: the right chunk never reached the LLM.
    print(f"\n--- Retrieved top-{args.top_k} chunks ({t_retrieve * 1000:.0f} ms) ---")
    for n, (doc, score) in enumerate(results, start=1):
        preview = " ".join(doc.page_content.split())[:140]
        print(f"[{n}] score={score:.3f}  ({cite_label(doc)}, chunk {doc.metadata['chunk_index']})")
        print(f"     {preview}...")

    if chain is None:
        return
    t0 = time.perf_counter()
    response = chain.invoke({"context": format_context(results), "question": question})
    print(f"\n--- Answer ({time.perf_counter() - t0:.1f} s) ---\n{response}")
    print("\n--- Sources ---")
    for n, (doc, _) in enumerate(results, start=1):
        print(f"[{n}] {cite_label(doc)}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Minimal in-memory RAG playground")
    parser.add_argument("file", type=Path, help="PDF, Markdown or text file")
    parser.add_argument("-q", "--question", help="Ask one question and exit (default: interactive)")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--retrieve-only", action="store_true", help="Skip the LLM; show retrieval only")
    args = parser.parse_args()

    # Steps 1-3 run ONCE per file (that's "ingestion")...
    t0 = time.perf_counter()
    docs = load_file(args.file)
    chunks = chunk_documents(docs, args.chunk_size, args.chunk_overlap)
    sizes = [len(c.page_content) for c in chunks]
    print(
        f"Loaded {len(docs)} document(s) -> {len(chunks)} chunks "
        f"(chars: min={min(sizes)}, avg={sum(sizes) // len(sizes)}, max={max(sizes)})"
    )

    embedder = OllamaEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    matrix = embed_chunks(embedder, chunks)
    print(f"Embedded into a {matrix.shape[0]}x{matrix.shape[1]} matrix in {time.perf_counter() - t0:.1f} s")

    chain = None if args.retrieve_only else build_chain(os.getenv("LLM_MODEL", "gemini-2.5-flash"))

    # ...while steps 4-5 run once per QUESTION (that's the "query" pipeline).
    if args.question:
        answer(args.question, args, embedder, chunks, matrix, chain)
        return
    print("\nAsk questions about the document (empty line or Ctrl+D to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError:
            break
        if not question:
            break
        answer(question, args, embedder, chunks, matrix, chain)


if __name__ == "__main__":
    main()
