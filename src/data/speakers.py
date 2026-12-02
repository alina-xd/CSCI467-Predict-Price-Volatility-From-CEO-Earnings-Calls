"""Stage 0.3: speaker roles, prepared-remarks vs Q&A split, and CEO identification.

Speaker labels in this dataset carry no titles. They are either "Name" or
"Name - Affiliation", and some older transcripts start with "Executives" /
"Analysts" header segments listing participants. So the CEO is found by
searching the operator/IR introduction and the prepared remarks for a CEO title
("Chief Executive Officer", "Chief Executive", "CEO", "Founder") next to a
management speaker's name. Calls where no CEO is found have no CEO text.

Two versions of the CEO search (CEO_FINDER, or --ceo-finder):
  midterm  the search used for the submitted midterm report (default). Its original
           code depended on Python's string-hash order on 22 calls; it is made
           deterministic here, and those 22 calls are pinned to the picks the report
           used (ceo_pins_midterm.json), so the report's dataset is reproduced exactly.
  fixed    later corrections: deterministic order, no mis-parsed labels (e.g. "and")
           as candidates, a name after the title is not used across a ";" list
           separator ("Jane Doe, our CEO; John Roe, our CFO"), and future CEOs
           ("CEO elect", "our next CEO") do not count. Used for the final report.

Writes data/interim/sections.parquet.
Usage: python -m src.data.speakers [--limit N] [--ceo-finder midterm|fixed]
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import DATA_LOGS, SECTIONS_PATH, TRANSCRIPTS_PATH

HEADER_SPEAKERS = {
    "executives", "analysts", "corporate participants", "conference call participants",
    "company participants", "other participants", "participants", "presentation",
    "question and answer", "questions and answers",
}
OPERATOR_RE = re.compile(r"^(operator|moderator|coordinator|conference operator)\b", re.I)
QA_START_RE = re.compile(
    r"(question[- ]and[- ]answer|questions? and answers?|q\s*&\s*a|first question|"
    r"open (it |the call |the line |the floor |up )?(up )?(for|to) questions|"
    r"\[operator instructions\]|queue up for questions|take (your |our )?(first )?questions?)",
    re.I,
)
CEO_RE = re.compile(r"\b(chief executive officer|chief executive|ceo|founder)\b", re.I)
CEO_EXCLUDE_RE = re.compile(r"\b(former|deputy|incoming|retired|emeritus|segment|division|group|unit)\b", re.I)
NAME_SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "phd", "ph.d.", "md", "cpa"}
CEO_FINDER = "midterm"
MIDTERM_PINS_PATH = Path(__file__).with_name("ceo_pins_midterm.json")


def split_speaker(label: str) -> tuple[str, str]:
    label = (label or "").strip()
    if " - " in label:
        name, aff = label.split(" - ", 1)
        return name.strip(), aff.strip()
    return label, ""


def name_tokens(name: str) -> list[str]:
    toks = [t.strip(".,").lower() for t in name.split()]
    return [t for t in toks if t and t not in NAME_SUFFIXES]


def last_name(name: str) -> str:
    toks = name_tokens(name)
    return toks[-1] if toks else ""


def first_name(name: str) -> str:
    toks = name_tokens(name)
    return toks[0] if toks else ""


def words(text: str) -> int:
    return len(text.split())


def parse_call(segments: list[dict]) -> dict:
    """Split one transcript into roles and sections (no CEO yet)."""
    header_names = {"exec": set(), "analyst": set()}
    segs = []
    for s in segments:
        name, aff = split_speaker(s["speaker"])
        low = name.lower().strip(" :")
        if low in HEADER_SPEAKERS:
            # header segments list participants: "Name - Company Name - Company ..."
            key = "analyst" if "analyst" in low or "conference call" in low or "other" in low else "exec"
            for m in re.finditer(r"([A-Z][\w.'\-]+(?:\s+[A-Z][\w.'\-]*){1,3})\s+-\s", s["text"]):
                header_names[key].add(last_name(m.group(1)))
            continue
        segs.append({"name": name, "aff": aff, "text": s["text"] or "",
                     "is_op": bool(OPERATOR_RE.match(name)) or name == ""})

    # Q&A boundary: first operator segment (after someone else spoke) that announces questions;
    # fallback: first segment by a header-listed analyst.
    qa_start = None
    seen_non_op = False
    for i, s in enumerate(segs):
        if not s["is_op"]:
            seen_non_op = True
        elif seen_non_op and QA_START_RE.search(s["text"]):
            qa_start = i
            break
    if qa_start is None and header_names["analyst"]:
        for i, s in enumerate(segs):
            if not s["is_op"] and last_name(s["name"]) in header_names["analyst"]:
                qa_start = i
                break
    qa_found = qa_start is not None
    if qa_start is None:
        qa_start = len(segs)

    # management = non-operator speakers in the prepared part, plus header-listed executives
    mgmt = {s["name"] for s in segs[:qa_start] if not s["is_op"]}
    if header_names["exec"]:
        mgmt |= {s["name"] for s in segs if last_name(s["name"]) in header_names["exec"]}
    mgmt_aff = Counter(s["aff"] for s in segs if s["name"] in mgmt and s["aff"])
    company_aff = mgmt_aff.most_common(1)[0][0] if mgmt_aff else None
    if company_aff:  # "Name - Company" format: anyone sharing management's affiliation is management
        mgmt |= {s["name"] for s in segs if s["aff"] == company_aff}

    # analysts: non-management speakers in Q&A (header list, or introduced by the operator)
    op_qa_text = " ".join(s["text"] for s in segs[qa_start:] if s["is_op"]).lower()
    analysts = set()
    for s in segs[qa_start:]:
        if s["is_op"] or s["name"] in mgmt:
            continue
        ln = last_name(s["name"])
        if ln in header_names["analyst"] or (ln and ln in op_qa_text) or company_aff:
            analysts.add(s["name"])
        elif ln not in header_names["exec"]:
            analysts.add(s["name"])  # unknown speaker in Q&A: most likely an analyst

    return {"segs": segs, "qa_start": qa_start, "qa_found": qa_found, "mgmt": mgmt, "analysts": analysts}


GENERIC_NAME_WORDS = {"inc", "corp", "corporation", "company", "co", "the", "group", "holdings", "plc", "ltd", "&"}


def company_words(company_name) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", str(company_name or "").lower())
    return {t for t in toks if t not in GENERIC_NAME_WORDS and len(t) > 2}


def intro_text(segs, qa_start) -> str:
    return " ".join(s["text"] for s in segs[: max(qa_start, 1)][:12])


def find_ceo_in_text(segs, qa_start, mgmt, company_name=None, version=None) -> list[str]:
    """Return management names that appear next to a CEO phrase in the prepared part."""
    fixed = (version or CEO_FINDER) == "fixed"
    intro = intro_text(segs, qa_start)
    own = company_words(company_name) | {"the company", "our company"}
    cand_last = {}
    for m in sorted(mgmt):  # sorted: the result must not depend on set order
        ln = last_name(m)
        # (fixed) only proper names: skips mis-parsed speaker labels such as "and"
        if len(ln) >= 2 and (not fixed or next((ch for ch in m if ch.isalpha()), "").isupper()):
            cand_last.setdefault(ln, set()).add(m)
    if not cand_last:
        return []
    name_hits = []  # (position, end, name)
    for ln, names in cand_last.items():
        for mm in re.finditer(r"\b" + re.escape(ln) + r"\b", intro, re.I):
            name_hits.append((mm.start(), mm.end(), ln))
    if fixed:
        name_hits.sort()
    scores = Counter()
    for c in CEO_RE.finditer(intro):
        ctx = intro[max(0, c.start() - 40): c.end() + 25]
        if CEO_EXCLUDE_RE.search(ctx):
            continue
        # (fixed) future CEOs: "CEO elect", "CEO-designate", "our next CEO"
        if fixed and (re.match(r"[\s-]*(elect|designate)\b", intro[c.end(): c.end() + 15], re.I) or
                      re.search(r"\bnext\s+$", intro[max(0, c.start() - 10): c.start()], re.I)):
            continue
        # "CEO of <something>" only counts if <something> is this company (not "CEO of AWS")
        of = re.match(r"\s+of\s+(the\s+)?([\w.&'-]+)", intro[c.end(): c.end() + 40], re.I)
        if of and of.group(2).lower() not in own:
            continue
        # name before the title: "Jane Doe, our Chairman and CEO" (allow up to ~70 chars of title words)
        # (fixed: a ";" in between means the name belongs to another item of a list:
        #  "Jane Doe, our CEO; John Roe, our CFO")
        stops = set(".;") if fixed else {"."}
        before = [h for h in name_hits if 0 <= c.start() - h[1] <= 70 and not stops & set(intro[h[1]:c.start()])]
        # title before the name: "our CEO, Jane Doe"
        after = [h for h in name_hits if 0 <= h[0] - c.end() <= 30 and not (fixed and ";" in intro[c.end():h[0]])]
        best = None
        if after and (not before or (after[0][0] - c.end()) < 6):
            best = min(after, key=lambda h: h[0] - c.end())
        elif before:
            best = min(before, key=lambda h: c.start() - h[1])
        if best:
            scores[best[2]] += 1
    if not scores:
        return []
    top = scores.most_common()  # ties keep text order (first title mention first)
    keep = [ln for ln, n in top if n == top[0][1]][:2]  # allow co-CEOs
    return sorted({nm for ln in keep for nm in cand_last[ln]})


def build_row(call, parsed, ceo_names) -> dict:
    segs, qa = parsed["segs"], parsed["qa_start"]
    ceo_lasts = {last_name(n) for n in ceo_names}
    is_ceo = lambda s: (s["name"] in ceo_names) or (s["name"] in parsed["mgmt"] and last_name(s["name"]) in ceo_lasts)
    ceo_prep = "\n".join(s["text"] for s in segs[:qa] if is_ceo(s))
    ceo_qa = "\n".join(s["text"] for s in segs[qa:] if is_ceo(s))
    all_prep = "\n".join(s["text"] for s in segs[:qa] if not s["is_op"])
    all_qa = "\n".join(s["text"] for s in segs[qa:] if not s["is_op"])
    prep_words = sum(words(s["text"]) for s in segs[:qa])
    qa_words = sum(words(s["text"]) for s in segs[qa:])
    total_words = prep_words + qa_words
    ceo_words = words(ceo_prep) + words(ceo_qa)
    return {
        "call_id": call.call_id,
        "ceo_names": json.dumps(sorted(ceo_names)),
        "qa_found": parsed["qa_found"],
        "n_segments": len(segs),
        "n_mgmt": len(parsed["mgmt"]),
        "n_analysts": len(parsed["analysts"]),
        "n_questions": sum(1 for s in segs[qa:] if s["name"] in parsed["analysts"]),
        "ceo_prepared_text": ceo_prep,
        "ceo_qa_text": ceo_qa,
        "all_prepared_text": all_prep,
        "all_qa_text": all_qa,
        "ceo_prepared_words": words(ceo_prep),
        "ceo_qa_words": words(ceo_qa),
        "ceo_word_count": ceo_words,
        "ceo_word_share": ceo_words / total_words if total_words else 0.0,
        # CEO share of all words in each part (prepared remarks / Q&A), operator included
        "ceo_prepared_share": words(ceo_prep) / prep_words if prep_words else 0.0,
        "ceo_qa_share": words(ceo_qa) / qa_words if qa_words else 0.0,
        "speaker_names": json.dumps(sorted({s["name"] for s in segs if not s["is_op"]})),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ceo-finder", choices=["midterm", "fixed"], default=CEO_FINDER)
    args = ap.parse_args()
    pins = json.loads(MIDTERM_PINS_PATH.read_text()) if args.ceo_finder == "midterm" else {}

    df = pd.read_parquet(TRANSCRIPTS_PATH, columns=["call_id", "company_name", "segments"])
    if args.limit:
        df = df.head(args.limit)

    rows = []
    for call in df.itertuples(index=False):
        p = parse_call(json.loads(call.segments))
        if call.call_id in pins:
            ceo = pins[call.call_id]
        else:
            ceo = find_ceo_in_text(p["segs"], p["qa_start"], p["mgmt"], call.company_name, args.ceo_finder)
        rows.append(build_row(call, p, set(ceo)))

    out = pd.DataFrame(rows)
    out.to_parquet(SECTIONS_PATH, index=False)
    stats = {
        "ceo_finder": args.ceo_finder,
        "n": len(out),
        "ceo_found": int((out["ceo_names"] != "[]").sum()),
        "qa_found_frac": float(out["qa_found"].mean()),
        "ceo_words_median": float(out["ceo_word_count"].median()),
        "ceo_share_median": float(out["ceo_word_share"].median()),
        "n_questions_median": float(out["n_questions"].median()),
        "ceo_no_qa_words_frac": float((out["ceo_qa_words"] == 0).mean()),
    }
    DATA_LOGS.mkdir(parents=True, exist_ok=True)
    (DATA_LOGS / "2_speakers_log.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
