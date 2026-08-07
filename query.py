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
from typing import List

import anthropic
import chromadb
import voyageai
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()  # reads .env in the current directory, if present

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rhf_season_review"
EMBED_MODEL = "voyage-3.5"
CLAUDE_MODEL = "claude-sonnet-4-6"
TOP_K = 8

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


class AskResponse(BaseModel):
    answer: str
    sources: List[Source] = []
    debug_chunks: List[DebugChunk] = []


def retrieve(question: str, top_k: int) -> List[dict]:
    vo = get_voyage_client()
    collection = get_chroma_collection()

    # input_type="query" (vs "document" used at ingest time) is a Voyage-specific
    # optimization -- asymmetric embedding for queries vs. indexed content
    # improves retrieval accuracy over embedding both the same way.
    result = vo.embed([question], model=EMBED_MODEL, input_type="query")
    query_embedding = result.embeddings[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        chunks.append(
            {
                "text": doc,
                "section": meta.get("section", ""),
                "label": meta.get("label", ""),
                "distance": dist,
            }
        )
    return chunks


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
                text=c["text"], section=c["section"], label=c["label"], distance=c["distance"]
            )
            for c in chunks
        ]

    return AskResponse(answer=answer_text, sources=sources, debug_chunks=debug_chunks)


@app.get("/health")
def health():
    return {"status": "ok"}


# Serve the simple UI at the root URL. Mounted last so it doesn't shadow
# the /ask and /health API routes above.
app.mount("/", StaticFiles(directory="static", html=True), name="static")