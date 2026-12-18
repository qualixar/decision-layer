#!/usr/bin/env python3
"""Calibrate the front-door gate's ``tau`` and ``delta`` on a labelled prompt set (2.0.4, A6).

    python3 tools/calibrate_front_door.py --labels data/labelled-prompts.jsonl --seed 7 [--write]

Labels: one JSON per line ``{"id", "conversation_id", "prompt", "lane", "why"}``, ``lane`` one of the
seven lanes or ``"none"``. The file holds private prompts: it lives in ``data/`` (git-ignored) and the
script prints no prompt text.

Method. The exemplars in ``front_door_lanes.json`` are written by hand (generic, no prompt of a
person), so they cannot leak from the labelled set and the labels need no cross-validation against
them. Rows are split 80/20 BY CONVERSATION (seeded). On the 80% the grid
``tau`` 0.20..0.70 step 0.05 x ``delta`` 0.02..0.30 step 0.02 is scored: precision is correct emits
over all emits (a ``none`` row that emits is an error), coverage is emits over the non-``none`` rows.
The chosen point has the highest coverage with precision >= 0.90 (ties: larger delta). The 20% is
evaluated ONCE with that point and reported with Wilson 95% intervals. No point reaching 0.90 is a
failure that is reported, never hidden: the target is not lowered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"))

from jev_auto.v2 import front_door as fd  # noqa: E402

TARGET = 0.90
TAUS = [round(0.20 + 0.05 * i, 2) for i in range(11)]
DELTAS = [round(0.02 * i, 2) for i in range(1, 16)]
MIN_EMITS = 5


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = min(1.0, k / n)
    centre, spread = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return p, max(0.0, (centre - spread) / d), min(1.0, (centre + spread) / d)


def split(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """80/20 by conversation: a conversation is wholly in one side."""
    convs = sorted({r["conversation_id"] for r in rows})
    random.Random(seed).shuffle(convs)
    want, test, count = 0.2 * len(rows), set(), 0
    sizes = {c: sum(1 for r in rows if r["conversation_id"] == c) for c in convs}
    for c in convs:
        if count < want:
            test.add(c)
            count += sizes[c]
    return [r for r in rows if r["conversation_id"] not in test], [r for r in rows if r["conversation_id"] in test]


def observe(rows: list[dict], lanes: dict, index, agg: str = "max") -> list[dict]:
    """Per row: pre-gate verdict and the best lane's score, lexical evidence and margin."""
    out = []
    for r in rows:
        cleaned = fd.clean_prompt(r["prompt"])
        base = {"id": r["id"], "label": r["lane"], "lane": None, "score": 0.0, "margin": 0.0, "lex": 0.0, "pre": ""}
        if len(cleaned) < fd.MIN_CLEAN_CHARS:
            out.append({**base, "pre": "TOO_SHORT"})
            continue
        clauses = fd.weighted_clauses(cleaned)
        if not clauses:
            out.append({**base, "pre": "ALL_NEGATED"})
            continue
        res = index.shortlist_weighted(clauses, top_k=len(index.tools))
        per: dict[str, list[tuple[float, float]]] = {}
        for c in res.candidates:
            per.setdefault(c.id.split(".")[1], []).append((fd.W_SEM * c.semantic + fd.W_LEX * c.lexical, c.lexical))
        ranked = []
        for lane, docs in per.items():
            docs.sort(reverse=True)
            s = docs[0][0] if agg == "max" else sum(d[0] for d in docs[:2]) / len(docs[:2])
            ranked.append((lane, s, docs[0][1]))
        ranked.sort(key=lambda t: (-t[1], t[0]))
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        out.append({**base, "lane": ranked[0][0], "score": ranked[0][1], "lex": ranked[0][2],
                    "margin": ranked[0][1] - second})
    return out


def emits(o: dict, tau: float, delta: float) -> bool:
    return not o["pre"] and o["lex"] > 0 and o["score"] >= tau and o["margin"] >= delta


def evaluate(obs: list[dict], tau: float, delta: float) -> dict:
    emitted = [o for o in obs if emits(o, tau, delta)]
    correct = sum(1 for o in emitted if o["label"] == o["lane"])
    positives = sum(1 for o in obs if o["label"] != "none")
    return {"tau": tau, "delta": delta, "emits": len(emitted), "correct": correct,
            "precision": correct / len(emitted) if emitted else 0.0,
            "coverage": len(emitted) / positives if positives else 0.0, "positives": positives}


def grid(obs: list[dict]) -> list[dict]:
    return [evaluate(obs, t, d) for t in TAUS for d in DELTAS]


def choose(table: list[dict]) -> dict | None:
    ok = [r for r in table if r["precision"] >= TARGET and r["emits"] >= MIN_EMITS]
    return max(ok, key=lambda r: (r["coverage"], r["delta"])) if ok else None


def old_gate(prompt: str) -> str | None:
    """The 2.0.3 front door, for the before/after table: the lane with most keyword substrings."""
    from jev_auto.v2.skill_discovery import _INTENT_RULES

    text = " ".join(prompt.lower().split())
    if len(text) < 16:
        return None
    best, hits = None, 0
    for lane, keywords, _recipe, _tokens in _INTENT_RULES:
        n = sum(1 for kw in keywords if kw in text)
        if n > hits:
            best, hits = lane, n
    return best


def compare(rows: list[dict], lanes: dict, tau: float, delta: float) -> dict:
    """Old gate against the new one on the same rows (precision, coverage, with Wilson intervals)."""
    index = fd.build_index(lanes)
    new = observe(rows, lanes, index)
    positives = sum(1 for r in rows if r["lane"] != "none")
    out = {}
    old_emit = [(r["lane"], old_gate(r["prompt"])) for r in rows if old_gate(r["prompt"])]
    out["old"] = (len(old_emit), sum(1 for a, b in old_emit if a == b))
    new_emit = [o for o in new if emits(o, tau, delta)]
    out["new"] = (len(new_emit), sum(1 for o in new_emit if o["label"] == o["lane"]))
    out["positives"] = positives
    out["rows"] = len(rows)
    return out


def run(rows: list[dict], lanes: dict, seed: int) -> dict:
    train, test = split(rows, seed)
    index = fd.build_index(lanes)
    result = {"rows": len(rows), "train": len(train), "test": len(test)}
    for agg in ("max", "top2"):
        pick = choose(grid(observe(train, lanes, index, agg)))
        entry = {"chosen": pick}
        if pick:
            ev = evaluate(observe(test, lanes, index, agg), pick["tau"], pick["delta"])
            entry["test"] = {**ev, "precision_ci": wilson(ev["correct"], ev["emits"]),
                             "coverage_ci": wilson(ev["emits"], ev["positives"])}
        result[agg] = entry
        if pick:
            break          # the first aggregation that reaches the target is kept
    return result


def render(res: dict) -> str:
    lines = [f"rows {res['rows']} (train {res['train']}, test {res['test']})"]
    for agg in ("max", "top2"):
        if agg not in res:
            continue
        e = res[agg]
        if not e["chosen"]:
            lines.append(f"{agg}: CONSTANT-FAIL no (tau, delta) reaches precision {TARGET} on the 80%")
            continue
        c, t = e["chosen"], e["test"]
        lines.append(f"{agg}: chosen tau={c['tau']} delta={c['delta']} train precision {c['precision']:.2f} "
                     f"coverage {c['coverage']:.2f} ({c['emits']} emits)")
        p, c_ = t["precision_ci"], t["coverage_ci"]
        lines.append(f"{agg}: TEST (once) precision {p[0]:.2f} [{p[1]:.2f}, {p[2]:.2f}] over {t['emits']} emits; "
                     f"coverage {c_[0]:.2f} [{c_[1]:.2f}, {c_[2]:.2f}] over {t['positives']} non-none rows")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--write", action="store_true", help="write the chosen tau and delta into the lanes file")
    args = ap.parse_args()
    rows = [json.loads(x) for x in Path(args.labels).read_text(encoding="utf-8").splitlines() if x.strip()]
    lanes = json.loads(fd.LANES_FILE.read_text(encoding="utf-8"))
    res = run(rows, lanes, args.seed)
    print(render(res))
    _tr, te = split(rows, args.seed)
    cmp = compare(te, lanes, float(lanes["tau"]), float(lanes["delta"]))
    for name in ("old", "new"):
        emitted, correct = cmp[name]
        p, c = wilson(correct, emitted), wilson(emitted, cmp["positives"])
        print(f"{name} gate on the {cmp['rows']}-row test split: {emitted} emits, precision {p[0]:.2f} "
              f"[{p[1]:.2f}, {p[2]:.2f}], coverage {c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]")
    if args.write:
        for agg in ("max", "top2"):
            if res.get(agg, {}).get("chosen"):
                lanes["tau"], lanes["delta"] = res[agg]["chosen"]["tau"], res[agg]["chosen"]["delta"]
                fd.LANES_FILE.write_text(json.dumps(lanes, indent=1, ensure_ascii=False), encoding="utf-8")
                print(f"wrote tau={lanes['tau']} delta={lanes['delta']} (aggregation {agg})")
                break
        else:
            print("no point reached the target: front_door_lanes.json unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
