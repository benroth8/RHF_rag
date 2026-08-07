"""
ingest.py

Reads the RHF season review text, splits it into meaningful chunks
(one per section / one per day), embeds each chunk with Voyage AI,
and stores the embeddings in a local persistent Chroma vector store.

Run this once (and again any time the source doc changes) before
running query.py.

Setup:
    pip install -r requirements.txt
    export VOYAGE_API_KEY="your-voyage-key"      # free tier at voyageai.com
    python ingest.py
"""

import os
import re
import chromadb
import voyageai
from dotenv import load_dotenv

load_dotenv()  # reads .env in the current directory, if present

DATA_PATH = "data/rhf_2026_season_review.txt"
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rhf_season_review"

# Voyage's recommended general-purpose embedding model as of writing.
# Check https://docs.voyageai.com/docs/embeddings for the current default.
EMBED_MODEL = "voyage-3.5"


def load_document(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_document(text: str) -> list[dict]:
    """
    Splits the doc into chunks along its natural structure:
    - Each '## ' section (Summary, Analytics, Future Adjustments) becomes its own chunk.
    - The day-by-day section is split so each day (line starting with a date
      like 'March 25 --') becomes its own chunk, since that's the natural
      unit someone would ask a question about ("What happened on May 6?").

    This kind of structure-aware chunking (rather than fixed-size splitting)
    is the main design decision in a RAG pipeline worth being able to speak to
    in an interview -- naive fixed-length chunking would cut a day's recap
    in half and hurt retrieval quality.
    """
    chunks = []

    # Split top-level on '## ' headers first
    sections = re.split(r"\n(?=## )", text)

    # Note: no leading ^ anchor here -- this pattern string gets reused inside
    # a lookahead for re.split() below, where ^ would only match position 0
    # of the whole string (not each line) unless re.MULTILINE is set on that
    # call too. Since we always split on "\n\n" immediately before this
    # pattern, we're already guaranteed to be at a line start, so the anchor
    # is unnecessary and safer to omit.
    # Non-capturing group is important here: re.split() splices any *captured*
    # groups back into the result list as separate items, which silently
    # produced junk "March" / "April" chunks when this used a capturing group.
    day_pattern = re.compile(
        r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}\s+--"
    )

    for section in sections:
        section = section.strip()
        if not section:
            continue

        header_match = re.match(r"^##\s*(.+)", section)
        header = header_match.group(1).strip() if header_match else "Intro"

        if header == "Day-by-Day Season Review":
            # Split into individual day entries
            lines = section.split("\n")
            body = "\n".join(lines[1:])  # drop the header line itself
            day_entries = re.split(r"\n\n(?=" + day_pattern.pattern + ")", body)
            for entry in day_entries:
                entry = entry.strip()
                if not entry:
                    continue
                date_match = day_pattern.match(entry)
                label = entry.split(" -- ")[0] if " -- " in entry else "Unknown date"
                chunks.append(
                    {
                        "text": entry,
                        "section": "Day-by-Day Season Review",
                        "label": label,
                    }
                )
        else:
            # Sub-split "Season Analytics" further by '### ' headers, since it
            # covers several distinct topics (team profit, opponent profit,
            # odds buckets, extra innings) that shouldn't be one giant chunk.
            subsections = re.split(r"\n(?=### )", section)
            for sub in subsections:
                sub = sub.strip()
                if not sub:
                    continue
                sub_header_match = re.match(r"^###\s*(.+)", sub)
                sub_label = sub_header_match.group(1).strip() if sub_header_match else header
                chunks.append(
                    {
                        "text": sub,
                        "section": header,
                        "label": sub_label,
                    }
                )

    return chunks


def main():
    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set VOYAGE_API_KEY before running ingest.py. "
            "Get a free key at https://dashboard.voyageai.com"
        )

    vo = voyageai.Client(api_key=api_key)

    print("Loading document...")
    text = load_document(DATA_PATH)

    print("Chunking...")
    chunks = chunk_document(text)
    print(f"Created {len(chunks)} chunks.")

    print("Embedding chunks with Voyage AI...")
    texts = [c["text"] for c in chunks]
    # Voyage recommends the "document" input_type for indexed content,
    # and "query" input_type at query time -- this measurably improves
    # retrieval quality vs using no input_type at all.
    result = vo.embed(texts, model=EMBED_MODEL, input_type="document")
    embeddings = result.embeddings

    print("Writing to Chroma vector store...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    # Reset the collection each run so re-ingesting doesn't duplicate chunks
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        embeddings=embeddings,
        documents=texts,
        metadatas=[{"section": c["section"], "label": c["label"]} for c in chunks],
    )

    print(f"Done. {len(chunks)} chunks embedded and stored in ./{CHROMA_PATH}")


if __name__ == "__main__":
    main()
