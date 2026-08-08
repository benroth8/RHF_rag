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
from pathlib import Path

import chromadb
import voyageai
from dotenv import load_dotenv

load_dotenv()  # reads .env in the current directory, if present

# Resolve relative to this file's own location, not the current working
# directory, so `python ingest.py` behaves the same regardless of where
# it's launched from.
BASE_DIR = Path(__file__).resolve().parent
NARRATIVE_PATH = str(BASE_DIR / "data" / "rhf_2026_season_review.txt")
BET_LOG_PATH = str(BASE_DIR / "data" / "rhf_2026_bet_log.csv")
FUND_OVERVIEW_PATH = str(BASE_DIR / "data" / "rhf_fund_overview.txt")
CHROMA_PATH = str(BASE_DIR / "chroma_db")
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


def chunk_fund_overview(text: str) -> list[dict]:
    """
    Chunks the fund overview one-pager by its '## ' section headers
    (Historical Performance, Fee Structure, Additional Fund Info, Risk
    Management, The Model, Disclaimer). Each section is short and
    self-contained, so one chunk per section is the right granularity here
    -- no need for the finer day-by-day splitting used on the narrative doc.
    """
    chunks = []
    sections = re.split(r"\n(?=## )", text)

    for section in sections:
        section = section.strip()
        if not section:
            continue
        header_match = re.match(r"^##\s*(.+)", section)
        if header_match:
            label = header_match.group(1).strip()
        else:
            # The doc's title/intro block before the first '## ' header
            label = "Fund Overview - Intro"
        chunks.append(
            {
                "text": section,
                "section": "Fund Overview",
                "label": label,
            }
        )

    return chunks


def compute_tiered_fee(roi_pct: float, investment: float) -> dict:
    """
    Applies RHF's documented tiered fee structure to a single year's ROI.

    Per the fund overview: fees are calculated on a TIERED basis -- each
    rate applies only to the portion of returns falling within that
    bracket, not to the total return. Brackets:
      Negative ROI:     0%
      0% - 25% ROI:     15%
      25% - 100% ROI:   30%
      Above 100% ROI:   45%

    E.g. a 140.9% ROI year doesn't pay 45% on the whole return -- it pays
    15% on the 0-25% slice, 30% on the 25-100% slice, and 45% only on the
    slice above 100%.
    """
    if roi_pct <= 0:
        return {
            "profit": round(investment * roi_pct / 100, 2),
            "fee": 0.0,
            "net_profit": round(investment * roi_pct / 100, 2),
            "ending_value": round(investment * (1 + roi_pct / 100), 2),
        }

    bracket_0_25 = min(roi_pct, 25)
    bracket_25_100 = max(0.0, min(roi_pct, 100) - 25)
    bracket_over_100 = max(0.0, roi_pct - 100)

    fee = investment * (
        (bracket_0_25 / 100) * 0.15
        + (bracket_25_100 / 100) * 0.30
        + (bracket_over_100 / 100) * 0.45
    )
    profit = investment * roi_pct / 100
    net_profit = profit - fee

    return {
        "profit": round(profit, 2),
        "fee": round(fee, 2),
        "net_profit": round(net_profit, 2),
        "ending_value": round(investment + net_profit, 2),
    }


def extract_historical_roi(text: str) -> list[dict]:
    """Parses the 'YYYY: X.X%' lines out of the fund overview's Historical
    Performance section."""
    years = []
    for m in re.finditer(r"(\d{4}):\s*([+-]?\d+\.\d+)%", text):
        years.append({"year": int(m.group(1)), "roi_pct": float(m.group(2))})
    return years


def build_fee_calculation_chunk(historical_roi: list[dict], example_investment: float = 100_000) -> list[dict]:
    """
    Precomputes exactly what a $100K investment would have paid in fees
    each year, applying RHF's real tiered fee structure to the real
    historical ROI figures.

    Same rationale as the earlier superlative chunks: this requires
    multi-step numeric reasoning across 7 different data points (each
    year's ROI run through a 4-bracket tiered formula), which retrieval +
    an LLM will not reliably get right on the fly, especially when
    negative-ROI daily snapshots from the 2026 season narrative are
    floating around the same vector store and can get mistaken for the
    season's actual final number. Precomputing removes that risk entirely.
    """
    lines = []
    total_fees = 0.0
    for y in sorted(historical_roi, key=lambda d: d["year"]):
        result = compute_tiered_fee(y["roi_pct"], example_investment)
        total_fees += result["fee"]
        lines.append(
            f"{y['year']}: ROI {y['roi_pct']:+.1f}%, profit "
            f"${result['profit']:,.2f}, fee ${result['fee']:,.2f}, "
            f"net to investor ${result['net_profit']:,.2f}, "
            f"ending value ${result['ending_value']:,.2f}"
        )

    text = (
        f"Fee Calculation Example -- ${example_investment:,.0f} investment, "
        f"applied to RHF's actual historical ROI by year using the real "
        f"tiered fee structure (0% on negative ROI, 15% on the 0-25% "
        f"bracket, 30% on the 25-100% bracket, 45% on the portion above "
        f"100%; each rate applies only to its own bracket of returns, not "
        f"the total return):\n\n"
        + "\n".join(lines)
        + f"\n\nTotal fees paid across all {len(historical_roi)} years on a "
        f"${example_investment:,.0f} investment (assuming the same "
        f"${example_investment:,.0f} were reinvested fresh each year, not "
        f"compounded across years): ${total_fees:,.2f}."
    )

    return [
        {
            "text": text,
            "section": "Fund Overview",
            "label": f"Fee Calculation Example (${example_investment:,.0f} investment, all years)",
        }
    ]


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
                    "portfolio_value": row["Portfolio Value"].strip(),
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
        eod = next((b for b in day_bets if b["portfolio_value"]), None)
        if eod:
            lines.append(
                f"  End of day: Portfolio {eod['portfolio_value']}, ROI {eod['roi']}"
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


def extract_daily_stats(text: str) -> list[dict]:
    """
    Parses the exact 'Record / Ending ROI / Daily Change' figures straight
    out of the narrative doc's day-by-day entries.

    This exists specifically to answer superlative questions ("what was the
    worst day", "best day", "biggest single-day swing") correctly. Semantic
    retrieval alone can't answer these: it fetches chunks that sound like a
    plausible match (dramatic language, e.g. "disaster", "collapse"), not
    the chunk with the mathematically lowest number. The only reliable fix
    is to actually compute the answer here, at ingest time, and embed it
    as its own explicit fact -- not to rely on the LLM to compare 94
    retrieved numbers correctly (it also won't reliably see all 94 if only
    a handful get retrieved for a given query).
    """
    stat_pattern = re.compile(
        r"((?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+\d{1,2})\s+--.*?"
        r"Record:\s*(\d+-\d+)\.\s*Ending ROI:\s*([+-]?\d+\.\d+)%\.\s*"
        r"Daily Change:\s*([+-]?\d+\.\d+)%",
        re.DOTALL,
    )
    entries = re.split(
        r"\n\n(?=(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2}\s+--)",
        text,
    )

    days = []
    for e in entries:
        m = stat_pattern.match(e.strip())
        if m:
            days.append(
                {
                    "label": m.group(1),
                    "record": m.group(2),
                    "ending_roi": float(m.group(3)),
                    "daily_change": float(m.group(4)),
                }
            )
    return days


def build_superlative_chunks(
    days: list[dict],
    day_narratives: dict[str, str] | None = None,
    narrative_depth: int = 10,
) -> list[dict]:
    """Precomputed season-wide facts, embedded as their own chunks so
    'best/worst day' style questions retrieve the actual correct answer
    instead of whatever sounds most dramatic.

    day_narratives, if provided, maps a day label (e.g. "April 16") to its
    full narrative chunk text. We embed the full narrative for the top
    `narrative_depth` best AND worst days directly INSIDE this chunk,
    ranked and labeled (1st, 2nd, 3rd...), rather than leaving them as
    separate chunks the retriever has to also happen to pick.

    Why rank-label and embed several, not just #1: a question like "what
    was the 2nd best day" has the exact same retrieval problem as "what
    was the best day" -- vector search can't tell the 2nd-best day's
    narrative apart from any other dramatic-sounding day, so without this,
    only the #1 day would reliably resolve and every other rank would keep
    failing the same way. Covering the top 10 of each answers the large
    majority of realistic "Nth best/worst" questions from one chunk that's
    already guaranteed to win retrieval for this topic.
    """
    if not days:
        return []

    day_narratives = day_narratives or {}
    depth = min(narrative_depth, len(days))

    by_daily_change = sorted(days, key=lambda d: d["daily_change"])
    worst_ranked = by_daily_change[:depth]
    best_ranked = list(reversed(by_daily_change[-depth:]))

    by_roi = sorted(days, key=lambda d: d["ending_roi"])
    season_low = by_roi[0]
    season_high = by_roi[-1]

    worst_lines = "; ".join(f"{d['label']} ({d['daily_change']:+.2f}%)" for d in worst_ranked)
    best_lines = "; ".join(f"{d['label']} ({d['daily_change']:+.2f}%)" for d in best_ranked)

    def ordinal(n: int) -> str:
        if 11 <= n % 100 <= 13:
            suffix = "th"
        else:
            suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"{n}{suffix}"

    superlative_text = (
        f"Season Superlatives (precomputed from all {len(days)} days of the season, "
        f"by exact Daily Change percentage -- this is the authoritative answer to "
        f"'best day' / 'worst day' / 'Nth best or worst day' questions):\n"
        f"The single WORST day of the season by daily ROI change was {worst_ranked[0]['label']} "
        f"at {worst_ranked[0]['daily_change']:+.2f}%. "
        f"The {depth} worst days in order were: {worst_lines}.\n"
        f"The single BEST day of the season by daily ROI change was {best_ranked[0]['label']} "
        f"at {best_ranked[0]['daily_change']:+.2f}%. "
        f"The {depth} best days in order were: {best_lines}.\n"
        f"The season's lowest point (Ending ROI trough) was {season_low['label']} "
        f"at {season_low['ending_roi']:+.2f}% ROI. "
        f"The season's highest point (Ending ROI peak) was {season_high['label']} "
        f"at {season_high['ending_roi']:+.2f}% ROI."
    )

    best_narratives = []
    for i, d in enumerate(best_ranked, start=1):
        text = day_narratives.get(d["label"], "").strip()
        if text:
            best_narratives.append(f"{ordinal(i)} BEST day ({d['label']}):\n{text}")

    worst_narratives = []
    for i, d in enumerate(worst_ranked, start=1):
        text = day_narratives.get(d["label"], "").strip()
        if text:
            worst_narratives.append(f"{ordinal(i)} WORST day ({d['label']}):\n{text}")

    if best_narratives:
        superlative_text += "\n\n--- Full narratives, best days ranked ---\n\n" + "\n\n".join(best_narratives)
    if worst_narratives:
        superlative_text += "\n\n--- Full narratives, worst days ranked ---\n\n" + "\n\n".join(worst_narratives)

    return [
        {
            "text": superlative_text,
            "section": "Season Analytics",
            "label": "Season Superlatives (Best/Worst Days)",
        }
    ]


def build_winrate_superlative_chunks(bets: list[dict], min_bets_threshold: int = 5) -> list[dict]:
    """
    Precomputed ranking of days by raw win-loss percentage, from the bet
    log CSV. Same rationale as build_superlative_chunks() above: this can't
    be answered reliably by retrieval alone.

    Includes BOTH an unfiltered ranking and a minimum-sample-size ranking,
    because raw win% is dominated by small-sample days (a 1-0 day is
    technically "100%", but isn't a meaningful answer to "best day" the way
    a 9-1 or 11-2 day is). Embedding both means the question gets answered
    accurately regardless of which framing the person actually wants.
    """
    by_day = defaultdict(lambda: {"w": 0, "l": 0})
    for b in bets:
        if b["result"] == "W":
            by_day[b["date_label"]]["w"] += 1
        elif b["result"] == "L":
            by_day[b["date_label"]]["l"] += 1

    days = []
    for label, rec in by_day.items():
        total = rec["w"] + rec["l"]
        if total == 0:
            continue
        days.append(
            {
                "label": label,
                "w": rec["w"],
                "l": rec["l"],
                "total": total,
                "pct": rec["w"] / total,
            }
        )

    def fmt(day_list):
        return "; ".join(
            f"{d['label']} ({d['w']}-{d['l']}, {d['pct']:.0%}, {d['total']} bets)"
            for d in day_list
        )

    # Unfiltered: every day, ranked purely by win pct (ties broken by more bets)
    all_sorted = sorted(days, key=lambda d: (-d["pct"], -d["total"]))
    top5_unfiltered = all_sorted[:5]
    bottom5_unfiltered = sorted(days, key=lambda d: (d["pct"], -d["total"]))[:5]

    # Filtered: only days with enough bets to be a meaningful sample
    qualified = [d for d in days if d["total"] >= min_bets_threshold]
    qualified_sorted = sorted(qualified, key=lambda d: (-d["pct"], -d["total"]))
    top5_qualified = qualified_sorted[:5]
    bottom5_qualified = sorted(qualified, key=lambda d: (d["pct"], -d["total"]))[:5]

    text = (
        f"Season Win-Rate Superlatives (precomputed from all {len(days)} days of "
        f"betting activity in the raw bet log -- this is the authoritative answer "
        f"to 'best/worst day by win percentage' questions):\n\n"
        f"Top 5 days by RAW win percentage, no minimum bet-count filter "
        f"(note: small-sample days like 1-0 show as 100% but aren't necessarily "
        f"the most impressive days): {fmt(top5_unfiltered)}.\n\n"
        f"Bottom 5 days by raw win percentage, no filter: {fmt(bottom5_unfiltered)}.\n\n"
        f"Top 5 days by win percentage AMONG DAYS WITH AT LEAST {min_bets_threshold} BETS "
        f"(a more meaningful ranking that filters out small-sample flukes): "
        f"{fmt(top5_qualified)}.\n\n"
        f"Bottom 5 days by win percentage among days with at least {min_bets_threshold} bets: "
        f"{fmt(bottom5_qualified)}."
    )

    return [
        {
            "text": text,
            "section": "Bet Log - By Odds Range",  # grouped with other precomputed bet-log stats
            "label": "Season Win-Rate Superlatives (Best/Worst Days by Win%)",
        }
    ]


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

    daily_stats = extract_daily_stats(narrative_text)

    # Build a label -> full narrative text lookup from the day-by-day chunks
    # we just created, so the superlative chunk below can embed the actual
    # best/worst day's story directly rather than depending on that separate
    # chunk also getting retrieved.
    day_narratives = {
        c["label"]: c["text"]
        for c in narrative_chunks
        if c["section"] == "Day-by-Day Season Review"
    }

    superlative_chunks = build_superlative_chunks(daily_stats, day_narratives)
    print(f"  {len(superlative_chunks)} precomputed superlative chunk(s) "
          f"(from {len(daily_stats)} parsed days)")
    all_chunks.extend(superlative_chunks)

    if os.path.exists(BET_LOG_PATH):
        print("Loading bet log CSV...")
        bets = load_bet_log(BET_LOG_PATH)
        bet_log_chunks = chunk_bet_log(bets)
        print(f"  {len(bet_log_chunks)} bet-log chunks "
              f"({len(bets)} raw bets across the season)")
        all_chunks.extend(bet_log_chunks)

        winrate_chunks = build_winrate_superlative_chunks(bets)
        print(f"  {len(winrate_chunks)} precomputed win-rate superlative chunk(s)")
        all_chunks.extend(winrate_chunks)
    else:
        print(f"  No bet log found at {BET_LOG_PATH}, skipping.")

    if os.path.exists(FUND_OVERVIEW_PATH):
        print("Loading fund overview one-pager...")
        overview_text = load_document(FUND_OVERVIEW_PATH)
        overview_chunks = chunk_fund_overview(overview_text)
        print(f"  {len(overview_chunks)} fund overview chunks")
        all_chunks.extend(overview_chunks)

        historical_roi = extract_historical_roi(overview_text)
        fee_chunks = build_fee_calculation_chunk(historical_roi)
        print(f"  {len(fee_chunks)} precomputed fee-calculation chunk(s) "
              f"(from {len(historical_roi)} parsed years)")
        all_chunks.extend(fee_chunks)
    else:
        print(f"  No fund overview found at {FUND_OVERVIEW_PATH}, skipping.")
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