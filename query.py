"""
query.py

A small FastAPI app exposing POST /ask, which:
  1. Embeds the user's question with Voyage AI (input_type="query")
  2. Retrieves the top-k most relevant chunks from the Chroma vector store
  3. Builds a prompt with those chunks as context
  4. Calls Claude to generate a grounded answer, citing which day(s) it drew from

Run:
    export ANTHROPIC_API_KEY="your-anthropic-key"
    export VOYAGE_API_KEY="your-voyage-key"
    uvicorn query:app --reload

Then:
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "What happened on May 25th?"}'
"""

import os
from pathlib import Path
from typing import List

import anthropic
import chromadb
import voyageai
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()  # reads .env in the current directory, if present

# Resolve relative to this file's own location, not the current working
# directory -- otherwise `uvicorn query:app` fails with "Directory 'static'
# does not exist" if it's ever launched from outside the project root.
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

CHROMA_PATH = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "rhf_season_review"
EMBED_MODEL = "voyage-3.5"
RERANK_MODEL = "rerank-2.5"
CLAUDE_MODEL = "claude-sonnet-4-6"
TOP_K = 8              # final number of chunks handed to Claude
CANDIDATE_K = 20       # wider pool pulled from vector search, before reranking

app = FastAPI(title="RHF Season Review RAG API")

# Initialize clients once at startup rather than per-request
_voyage_client: voyageai.Client | None = None
_anthropic_client: anthropic.Anthropic | None = None
_chroma_collection = None


def get_voyage_client() -> voyageai.Client:
    global _voyage_client
    if _voyage_client is None:
        api_key = os.environ.get("VOYAGE_API_KEY")
        if not api_key:
            raise RuntimeError("VOYAGE_API_KEY is not set")
        _voyage_client = voyageai.Client(api_key=api_key)
    return _voyage_client


def get_anthropic_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
    return _anthropic_client


def get_chroma_collection():
    global _chroma_collection
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        try:
            _chroma_collection = client.get_collection(COLLECTION_NAME)
        except Exception as e:
            raise RuntimeError(
                "Chroma collection not found. Run `python ingest.py` first."
            ) from e
    return _chroma_collection


class AskRequest(BaseModel):
    question: str
    top_k: int = TOP_K
    include_sources: bool = True   # short date/section labels, e.g. "May 25"
    debug: bool = False            # full retrieved chunk text + distance scores


class Source(BaseModel):
    date_or_section: str


class DebugChunk(BaseModel):
    text: str
    section: str
    label: str
    distance: float
    rerank_score: float | None = None


class AskResponse(BaseModel):
    answer: str
    sources: List[Source] = []
    debug_chunks: List[DebugChunk] = []


def retrieve(question: str, top_k: int) -> List[dict]:
    """
    Two-stage retrieval:
      1. Vector search pulls a wide candidate pool (CANDIDATE_K) from Chroma
         -- fast, but embedding similarity alone is a fairly blunt signal.
      2. Voyage's reranker re-scores those candidates against the actual
         question and we keep only the true top `top_k`.

    Why bother with a second stage: embedding search ranks by vector
    distance, which approximates relevance but often gets the ORDER wrong
    among the top handful of results -- exactly the kind of thing that
    made the earlier "worst day" bug easy to hit. A reranker looks at the
    actual query and each candidate document together (rather than
    comparing two vectors in isolation) and is measurably better at
    surfacing the truly most relevant chunk into the top spot.
    """
    vo = get_voyage_client()
    collection = get_chroma_collection()

    # input_type="query" (vs "document" used at ingest time) is a Voyage-specific
    # optimization -- asymmetric embedding for queries vs. indexed content
    # improves retrieval accuracy over embedding both the same way.
    embed_result = vo.embed([question], model=EMBED_MODEL, input_type="query")
    query_embedding = embed_result.embeddings[0]

    # Stage 1: wide candidate pool via vector search
    candidate_n = max(CANDIDATE_K, top_k)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_n,
    )

    candidates = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        candidates.append(
            {
                "text": doc,
                "section": meta.get("section", ""),
                "label": meta.get("label", ""),
                "distance": dist,
            }
        )

    if not candidates:
        return []

    # Stage 2: rerank the candidate pool, keep the true top `top_k`
    rerank_result = vo.rerank(
        query=question,
        documents=[c["text"] for c in candidates],
        model=RERANK_MODEL,
        top_k=top_k,
    )

    reranked = []
    for r in rerank_result.results:
        chunk = dict(candidates[r.index])
        chunk["rerank_score"] = r.relevance_score
        reranked.append(chunk)

    return reranked


def build_prompt(question: str, chunks: List[dict]) -> str:
    context_blocks = "\n\n---\n\n".join(
        f"[{c['section']} / {c['label']}]\n{c['text']}" for c in chunks
    )
    return f"""You are answering questions about the RHF 2026 season review document.
Use ONLY the context below to answer. If the context doesn't contain the
answer, say so rather than guessing.

Keep the answer tight: 2-4 sentences for a simple factual question, and no
more than a short paragraph even for a broader question. Skip preamble like
"Based on the context provided" -- just answer directly. Mention the
specific date(s) inline (e.g. "On May 25...") rather than a separate
citation list at the end.

Match the voice of the source material: blunt, dramatic, trash-talking
sports commentary. Use words like "terrorist," "bum," "ass," and "choke"
for bad performances, and equally hyped, over-the-top praise for big wins
and clutch plays -- the same energy as the season review doc itself. Don't
tone it down into neutral analyst-speak.

Do not use Markdown formatting (no **bold**, no bullet points, no headers).
Write in plain sentences only -- this response is displayed as raw text,
not rendered Markdown, so formatting characters would show up literally.

<context>
{context_blocks}
</context>

Question: {question}"""


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    chunks = retrieve(req.question, req.top_k)
    prompt = build_prompt(req.question, chunks)

    client = get_anthropic_client()
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}],
    )

    answer_text = "".join(
        block.text for block in response.content if block.type == "text"
    )

    sources = []
    if req.include_sources:
        # Dedupe labels -- multiple chunks can come from the same day/section
        seen = set()
        for c in chunks:
            if c["label"] not in seen:
                seen.add(c["label"])
                sources.append(Source(date_or_section=c["label"]))

    debug_chunks = []
    if req.debug:
        debug_chunks = [
            DebugChunk(
                text=c["text"],
                section=c["section"],
                label=c["label"],
                distance=c["distance"],
                rerank_score=c.get("rerank_score"),
            )
            for c in chunks
        ]

    return AskResponse(answer=answer_text, sources=sources, debug_chunks=debug_chunks)


@app.get("/health")
def health():
    return {"status": "ok"}


# Serve the simple UI at the root URL. Mounted last so it doesn't shadow
# the /ask and /health API routes above. Fails loudly with a clear message
# if the static folder is genuinely missing, rather than a bare traceback.
if not STATIC_DIR.exists():
    raise RuntimeError(
        f"Expected a 'static' folder at {STATIC_DIR} containing index.html, "
        f"but it doesn't exist. Make sure static/index.html was copied into "
        f"your project alongside query.py."
    )
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")