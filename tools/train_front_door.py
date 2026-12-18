#!/usr/bin/env python3
"""Train the front-door lane model and choose its ``tau`` (2.0.5, A6).

    python3 tools/train_front_door.py --labels data/labelled-prompts.jsonl --seed 7 [--write]

Labels: one JSON per line ``{"id", "conversation_id", "prompt", "lane", "why"}`` (``lane`` is one of
the seven lanes or ``"none"``). The file holds private prompts: it lives in ``data/`` (git-ignored)
and this script prints no prompt text. The hand-written exemplars of ``front_door_lanes.json`` are
added as extra training rows (each in its own group).

Method. Five-fold cross-validation GROUPED BY CONVERSATION: a model is scored only on conversations it
never saw. Out-of-fold results choose ``tau``: the lowest threshold whose precision (correct emits over
all emits; a ``none`` row that emits is an error) is at least 0.90 with at least 30 emits, i.e. the
highest coverage at that precision. No such point is reported as a failure, never hidden. With
``--write`` the final model (trained on all rows) is written to ``front_door_model.json`` together
with the cross-validation summary. Only words and word pairs seen in at least two groups are kept.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
sys.path.insert(0, str(RUNTIME))

from jev_auto.v2 import front_door as fd  # noqa: E402
from jev_auto.v2 import front_door_model as fm  # noqa: E402

TARGET = 0.90
MIN_EMITS = 30
ALPHA = 0.1
EPOCHS = 25
LR_RATE = 0.5
L2 = 1e-4
MIN_GROUPS = 2
FOLDS = 5
Z = 1.96


def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    centre = p + Z * Z / (2 * n)
    spread = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    denom = 1 + Z * Z / n
    return p, max(0.0, (centre - spread) / denom), min(1.0, (centre + spread) / denom)


def prompt_features(prompt: str) -> frozenset[str]:
    cleaned = fd.clean_prompt(prompt)
    return fm.features(fd.weighted_clauses(cleaned)) if cleaned else frozenset()


Row = tuple[frozenset, str, str]  # features, lane, group


def build_model(rows: list[Row], lanes: tuple[str, ...], tau: float) -> fm.LaneModel:
    idx = {lane: i for i, lane in enumerate(lanes)}
    n = len(lanes)
    groups: dict[str, set[str]] = collections.defaultdict(set)
    for feats, _lane, group in rows:
        for t in feats:
            groups[t].add(group)
    vocab_tokens = sorted(t for t, g in groups.items() if len(g) >= MIN_GROUPS)
    keep = set(vocab_tokens)
    rows = [(feats & keep, lane, group) for feats, lane, group in rows]

    # Naive Bayes (multinomial over feature presence)
    count = [collections.Counter() for _ in lanes]
    docs = [0] * n
    toks = [0] * n
    for feats, lane, _g in rows:
        i = idx[lane]
        docs[i] += 1
        for t in feats:
            count[i][t] += 1
            toks[i] += 1
    total = sum(docs)
    prior = tuple(math.log((docs[i] + 1) / (total + n)) for i in range(n))
    nb = {t: [math.log((count[i][t] + ALPHA) / (toks[i] + ALPHA * len(vocab_tokens))) for i in range(n)]
          for t in vocab_tokens}

    # Softmax regression, deterministic
    w = {t: [0.0] * n for t in vocab_tokens}
    bias = [0.0] * n
    order = list(range(len(rows)))
    rnd = random.Random(1)
    for epoch in range(EPOCHS):
        rnd.shuffle(order)
        step = LR_RATE / (1 + epoch * 0.3)
        for r in order:
            feats, lane, _g = rows[r]
            y = idx[lane]
            z = list(bias)
            for t in feats:
                wt = w[t]
                for i in range(n):
                    z[i] += wt[i]
            probs = fm._softmax(z)
            for i in range(n):
                g = probs[i] - (1.0 if i == y else 0.0)
                bias[i] -= step * g
                for t in feats:
                    w[t][i] -= step * (g + L2 * w[t][i])
    vocab = {t: (tuple(nb[t]), tuple(w[t])) for t in vocab_tokens}
    return fm.LaneModel(lanes, tau, prior, tuple(bias), vocab)


def load_rows(labels: Path) -> tuple[list[Row], list[Row], tuple[str, ...]]:
    own: list[Row] = []
    for line in labels.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            own.append((prompt_features(r["prompt"]), r["lane"], r["conversation_id"]))
    lanes_doc = fd.load_lanes()
    extra: list[Row] = []
    for lane, spec in sorted(lanes_doc["lanes"].items()):
        for n, text in enumerate(spec["exemplars"]):
            extra.append((prompt_features(text), lane, f"ex:{lane}:{n}"))
    lanes = tuple(sorted({r[1] for r in own} | {r[1] for r in extra}))
    return own, extra, lanes


def cross_validate(own: list[Row], extra: list[Row], lanes: tuple[str, ...], seed: int):
    groups = sorted({g for _f, _l, g in own})
    random.Random(seed).shuffle(groups)
    fold = {g: i % FOLDS for i, g in enumerate(groups)}
    out = []
    for k in range(FOLDS):
        train = [r for r in own if fold[r[2]] != k] + extra
        model = build_model(train, lanes, 0.0)
        for feats, lane, g in own:
            if fold[g] == k:
                a, b = fm.posteriors(model, feats) if feats else ([0.0] * len(lanes),) * 2
                mean = [(x + y) / 2 for x, y in zip(a, b)]
                top = max(range(len(lanes)), key=lambda i: mean[i])
                agree = a.index(max(a)) == top and b.index(max(b)) == top
                out.append((lane, lanes[top] if agree else fm.NONE_LANE, mean[top]))
    return out


def choose_tau(out) -> tuple[float | None, dict]:
    positives = sum(1 for lane, _p, _s in out if lane != fm.NONE_LANE)
    best = None
    for tau in [round(0.50 + 0.01 * i, 2) for i in range(0, 50)] + [0.995, 0.999]:
        emits = [(lane, pred) for lane, pred, s in out if pred != fm.NONE_LANE and s >= tau]
        ok = sum(1 for lane, pred in emits if lane == pred)
        if len(emits) >= MIN_EMITS and ok / len(emits) >= TARGET:
            cov = ok / positives
            if best is None or cov > best[1]:
                best = (tau, cov, len(emits), ok)
    if best is None:
        return None, {}
    tau, cov, n, ok = best
    return tau, {"tau": tau, "emits": n, "correct": ok, "precision": wilson(ok, n),
                 "coverage": wilson(ok, positives), "positives": positives}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    own, extra, lanes = load_rows(Path(args.labels))
    print(f"rows {len(own)} (+{len(extra)} exemplars), lanes {len(lanes)}, conversations "
          f"{len({g for _f, _l, g in own})}")
    out = cross_validate(own, extra, lanes, args.seed)
    tau, summary = choose_tau(out)
    if tau is None:
        print(f"CONSTANT-FAIL: no tau reaches precision {TARGET} with {MIN_EMITS}+ emits")
        return 1
    p, lo, hi = summary["precision"]
    c, clo, chi = summary["coverage"]
    print(f"tau {tau}: {summary['emits']} emits, {summary['correct']} correct; precision {p:.2f} "
          f"[{lo:.2f}, {hi:.2f}]; coverage {c:.2f} [{clo:.2f}, {chi:.2f}] of {summary['positives']} lane prompts")
    if args.write:
        model = build_model(own + extra, lanes, tau)
        doc = {"version": 1, "lanes": list(lanes), "tau": tau,
               "nb_prior": [round(x, 4) for x in model.nb_prior],
               "lr_bias": [round(x, 4) for x in model.lr_bias],
               "vocab": {t: [round(v, 3) for v in nb + lr] for t, (nb, lr) in sorted(model.vocab.items())},
               "cv": {"folds": FOLDS, "seed": args.seed, "rows": len(own), "emits": summary["emits"],
                      "correct": summary["correct"], "precision": [round(x, 3) for x in summary["precision"]],
                      "coverage": [round(x, 3) for x in summary["coverage"]]}}
        fm.MODEL_FILE.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
        print(f"wrote {fm.MODEL_FILE.name}: {len(model.vocab)} tokens, {fm.MODEL_FILE.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
