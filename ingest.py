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

import csv
import os
import re
from collections import defaultdict

import chromadb
import voyageai
from dotenv import load_dotenv

load_dotenv()  # reads .env in the current directory, if present

NARRATIVE_PATH = "data/rhf_2026_season_review.txt"
BET_LOG_PATH = "data/rhf_bets.csv"
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rhf_season_review"

# Voyage's recommended general-purpose embedding model as of writing.
# Check https://docs.voyageai.com/docs/embeddings for the current default.
EMBED_MODEL = "voyage-3.5"

MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}

ODDS_BUCKETS = [
    ("Heavy Favorites (-180 and up)", lambda o: o <= -180),
    ("Moderate Favorites (-130 to -179)", lambda o: -179 <= o <= -130),
    ("Slight Favorites (-101 to -129)", lambda o: -129 <= o <= -101),
    ("Slight Underdogs (+100 to +129)", lambda o: 100 <= o <= 129),
    ("Moderate Underdogs (+130 to +179)", lambda o: 130 <= o <= 179),
    ("Heavy Underdogs (+180 and up)", lambda o: o >= 180),
]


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


def normalize_date_label(date_str: str) -> str:
    """Converts '3/25' -> 'March 25' so bet-log chunks and narrative chunks
    use matching labels for the same day, keeping retrieval consistent."""
    month, day = date_str.strip().split("/")
    return f"{MONTH_NAMES[int(month)]} {int(day)}"


def american_odds_to_profit(odds: int) -> float:
    """Profit on a 1-unit win at the given American odds (loss is always -1
    under flat staking, which matches RHF's documented approach)."""
    if odds > 0:
        return odds / 100
    return 100 / abs(odds)


def load_bet_log(path: str) -> list[dict]:
    """Loads the raw CSV and computes each bet's actual net units.

    The 'Units' column in the sheet is a running CUMULATIVE total, not the
    per-bet result (confirmed by inspecting the raw file: it climbs/drops by
    a different amount each row rather than resetting). We diff consecutive
    rows to recover the true per-bet net -- falling back to the odds-implied
    profit/loss for the very first row, where there's no prior row to diff
    against.
    """
    bets = []
    prev_cumulative = 0.0

    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cumulative = float(row["Units"])
            net = cumulative - prev_cumulative
            prev_cumulative = cumulative

            odds = int(row["Odds"])
            bets.append(
                {
                    "date_raw": row["Date"],
                    "date_label": normalize_date_label(row["Date"]),
                    "team": row["Team"],
                    "odds": odds,
                    "result": row["Result"],
                    "net_units": round(net, 3),
                    "roi": row["ROI"].strip(),
                }
            )
    return bets


def chunk_bet_log(bets: list[dict]) -> list[dict]:
    """
    Builds three complementary layers of chunks from the raw bet log:

    1. Per-day chunks -- every bet placed that day, listed out, so a specific
       "what did I bet on May 6th" question retrieves the exact bet list
       (odds and per-bet units) rather than just the narrative summary.
    2. Per-team chunks -- every bet on a given team across the whole season,
       aggregated. This is what makes "how did I do backing the Yankees"
       answerable, since that answer depends on ALL Yankees bets, not just
       whichever 5 happen to be closest in embedding space to the question.
    3. Per-odds-bucket chunks -- same six buckets as the season review doc's
       analytics section, recomputed directly from the raw log.

    Semantic search alone can't reliably aggregate across 970 rows, so
    precomputing these aggregates at ingest time is what makes aggregate
    questions actually answerable at query time.
    """
    chunks = []

    # --- 1. Per-day chunks ---
    by_day = defaultdict(list)
    for b in bets:
        by_day[b["date_label"]].append(b)

    for date_label, day_bets in by_day.items():
        wins = sum(1 for b in day_bets if b["result"] == "W")
        losses = sum(1 for b in day_bets if b["result"] == "L")
        net = round(sum(b["net_units"] for b in day_bets), 3)

        lines = [f"Bet Log -- {date_label}: {wins}-{losses}, net {net:+.3f} units."]
        for b in day_bets:
            lines.append(
                f"  {b['team']} {b['odds']:+d} {b['result']} ({b['net_units']:+.3f}u)"
            )
        # Only ~94 rows in the whole CSV carry an end-of-day snapshot (the
        # last bet of each day) -- attach it when present.
        eod = next((b for b in day_bets if b["roi"]), None)
        if eod:
            lines.append(
                f"  End of day: ROI {eod['roi']}"
            )

        chunks.append(
            {
                "text": "\n".join(lines),
                "section": "Bet Log - Daily",
                "label": date_label,
            }
        )

    # --- 2. Per-team chunks ---
    by_team = defaultdict(list)
    for b in bets:
        by_team[b["team"]].append(b)

    for team, team_bets in by_team.items():
        wins = sum(1 for b in team_bets if b["result"] == "W")
        losses = sum(1 for b in team_bets if b["result"] == "L")
        net = round(sum(b["net_units"] for b in team_bets), 3)

        lines = [
            f"Bet Log -- Team: {team}. Backed {len(team_bets)} times, "
            f"record {wins}-{losses}, net {net:+.3f} units."
        ]
        for b in team_bets:
            lines.append(
                f"  {b['date_label']}: {b['odds']:+d} {b['result']} ({b['net_units']:+.3f}u)"
            )

        chunks.append(
            {
                "text": "\n".join(lines),
                "section": "Bet Log - By Team",
                "label": team,
            }
        )

    # --- 3. Per-odds-bucket chunks ---
    for bucket_label, in_bucket in ODDS_BUCKETS:
        bucket_bets = [b for b in bets if in_bucket(b["odds"])]
        if not bucket_bets:
            continue
        wins = sum(1 for b in bucket_bets if b["result"] == "W")
        losses = sum(1 for b in bucket_bets if b["result"] == "L")
        net = round(sum(b["net_units"] for b in bucket_bets), 3)
        per_bet = round(net / len(bucket_bets), 3) if bucket_bets else 0

        text = (
            f"Bet Log -- Odds Range: {bucket_label}. "
            f"{len(bucket_bets)} bets, record {wins}-{losses}, "
            f"net {net:+.3f} units, {per_bet:+.3f} units per bet."
        )
        chunks.append(
            {
                "text": text,
                "section": "Bet Log - By Odds Range",
                "label": bucket_label,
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

    print("Loading narrative document...")
    narrative_text = load_document(NARRATIVE_PATH)
    narrative_chunks = chunk_document(narrative_text)
    print(f"  {len(narrative_chunks)} narrative chunks")

    all_chunks = list(narrative_chunks)

    if os.path.exists(BET_LOG_PATH):
        print("Loading bet log CSV...")
        bets = load_bet_log(BET_LOG_PATH)
        bet_log_chunks = chunk_bet_log(bets)
        print(f"  {len(bet_log_chunks)} bet-log chunks "
              f"({len(bets)} raw bets across the season)")
        all_chunks.extend(bet_log_chunks)
    else:
        print(f"  No bet log found at {BET_LOG_PATH}, skipping.")

    print(f"Total chunks: {len(all_chunks)}")

    print("Embedding chunks with Voyage AI...")
    texts = [c["text"] for c in all_chunks]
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
        ids=[f"chunk-{i}" for i in range(len(all_chunks))],
        embeddings=embeddings,
        documents=texts,
        metadatas=[{"section": c["section"], "label": c["label"]} for c in all_chunks],
    )

    print(f"Done. {len(all_chunks)} chunks embedded and stored in ./{CHROMA_PATH}")


if __name__ == "__main__":
    main()