"""Build the RL training problem pool from AIME 1983-2024 (HF di-zhang-fdu/AIME_1983_2024, MIT license).

    python rl/build_pool.py            # writes rl/data/train_pool.jsonl and rl/data/train_pool_dropped.jsonl

Held out (never trained on):
  - 2024-2026: primary RL evaluation set (data/problems/aime_2024_2026.jsonl, curated wording);
  - 2018-2020: the team's curated secondary set (data/problems/aime_2018_2020.jsonl, judged 2018 samples).
Dropped:
  - problems whose statement needs a missing picture (image placeholder such as "AIME 1985 Problem 4.png", or a
    reference to a figure with neither [asy] code nor an inline array);
  - problems without a single integer answer in 0..999 (2022-II-8: "080 or 081").
"""
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data", "AIME_Dataset_1983_2024.csv")
OUT = os.path.join(HERE, "data", "train_pool.jsonl")
DROPPED = os.path.join(HERE, "data", "train_pool_dropped.jsonl")
HELD_OUT_YEARS = {2018, 2019, 2020, 2024, 2025, 2026}

_IMAGE_FILE = re.compile(r"\.(png|gif|jpe?g|svg)\b", re.IGNORECASE)
_FIGURE_REF = re.compile(r"as shown|shown (below|above|in the)|in the (figure|diagram)|the (figure|diagram|picture) "
                         r"(below|above)|pictured|(figure|diagram)s? below", re.IGNORECASE)
_INLINE_DRAWING = re.compile(r"\[asy\]|\\begin\{(array|tabular)\}", re.IGNORECASE)


def canonical_id(raw_id):
    """'1983-4' -> '1983-I-04' (single exam before 2000), '2002-II-4' -> '2002-II-04'."""
    m = re.fullmatch(r"(\d{4})-(?:(I{1,2})-)?(\d+)", raw_id.strip())
    year, part, num = m.groups()
    return f"{year}-{part or 'I'}-{int(num):02d}"


def drop_reason(row):
    q = row["Question"]
    if int(row["Year"]) in HELD_OUT_YEARS:
        return "held_out_year"
    if not re.fullmatch(r"\d{1,3}", row["Answer"].strip()):
        return "non_integer_answer"
    if _IMAGE_FILE.search(q):
        return "missing_image"
    if _FIGURE_REF.search(q) and not _INLINE_DRAWING.search(q):
        return "figure_reference_without_drawing"
    return None


def main():
    with open(SRC, newline="") as f:
        rows = list(csv.DictReader(f))
    kept, dropped = [], []
    for row in rows:
        rec = {"id": canonical_id(row["ID"]), "year": int(row["Year"]), "problem": row["Question"].strip(),
               "answer": row["Answer"].strip(), "source": "di-zhang-fdu/AIME_1983_2024:" + row["ID"]}
        reason = drop_reason(row)
        if reason:
            dropped.append({**rec, "drop_reason": reason})
        else:
            rec["answer"] = int(rec["answer"])
            kept.append(rec)
    ids = [r["id"] for r in kept]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for path, recs in ((OUT, kept), (DROPPED, dropped)):
        with open(path, "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    reasons = {}
    for r in dropped:
        reasons[r["drop_reason"]] = reasons.get(r["drop_reason"], 0) + 1
    print(f"{len(rows)} source rows -> {len(kept)} training problems ({min(r['year'] for r in kept)}-"
          f"{max(r['year'] for r in kept)}); dropped {reasons}")


if __name__ == "__main__":
    main()
