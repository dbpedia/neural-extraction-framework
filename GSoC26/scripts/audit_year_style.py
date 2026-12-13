#!/usr/bin/env python3
"""Offline audit: effect of the learned *Year value style on the frozen v14-final
predictions (results/final_clean). No LLM, no Redis, no network.

1. Recomputes the frozen macro F1 with the official metric
   (text2kg_harness.score_sentence / macro_average) and checks it is 0.6317.
2. Re-emits every *Year prediction the way the patched emitter would: the
   v14 emitter padded every bare year to "YYYY-01-01"; now it pads only when the
   TRAIN split pads that predicate (learn_value_formats(...)["year_style"]).
3. Rescores and prints the per-domain and macro deltas.

This rescores frozen predictions; it is not a pipeline re-run. Only *Year
objects change, so every other triple scores exactly as in the frozen run.

Usage (Text2KGBench at ~/Text2KGBench or TEXT2KG_DIR set):
    python3 scripts/audit_year_style.py
"""
import contextlib
import glob
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import text2kg_harness as h  # noqa: E402

RESULTS = os.path.join(HERE, "..", "results", "final_clean")
FROZEN_MACRO_F1 = 0.6317


def reemit(t, value_formats):
    """Patched emitter rule applied to a frozen prediction."""
    rel, obj = str(t["rel"]), str(t["obj"])
    m = re.fullmatch(r'(\d{4})-01-01', obj.strip('"'))
    if not (m and rel.endswith("Year")):
        return t
    if (value_formats.get(rel) or {}).get("year_style") == "padded":
        return t
    return {**t, "obj": m.group(1)}


def main():
    domains = sorted(os.path.basename(p)[len("results_"):-len(".json")]
                     for p in glob.glob(os.path.join(RESULTS, "results_*.json"))
                     if "__" not in os.path.basename(p))
    before, after, changed_triples = [], [], 0
    print(f"{'domain':26} {'F1 frozen':>9} {'F1 learned':>10} {'delta':>8}  *Year preds changed")
    for d in domains:
        with contextlib.redirect_stdout(io.StringIO()):
            vf = h.learn_value_formats(d)
        rows = json.load(open(os.path.join(RESULTS, f"results_{d}.json"), encoding="utf-8"))
        b, a, n = [], [], 0
        for r in rows:
            new_pred = [reemit(t, vf) for t in r["pred"]]
            n += sum(1 for x, y in zip(r["pred"], new_pred) if x is not y)
            b.append(h.score_sentence(r["pred"], r["gold"]))
            a.append(h.score_sentence(new_pred, r["gold"]))
        fb = sum(s[2] for s in b) / len(b)
        fa = sum(s[2] for s in a) / len(a)
        before.append(tuple(sum(s[i] for s in b) / len(b) for i in range(3)))
        after.append(tuple(sum(s[i] for s in a) / len(a) for i in range(3)))
        changed_triples += n
        if n:
            print(f"{d:26} {fb:9.4f} {fa:10.4f} {fa - fb:+8.4f}  {n}")
    mb, ma = h.macro_average(before)[2], h.macro_average(after)[2]
    print(f"\ndomains: {len(domains)}   *Year predictions re-emitted: {changed_triples}")
    print(f"macro F1 frozen : {mb:.4f}")
    print(f"macro F1 learned: {ma:.4f}  ({ma - mb:+.4f})")
    if round(mb, 4) != FROZEN_MACRO_F1:
        sys.exit(f"frozen macro F1 {mb:.4f} != {FROZEN_MACRO_F1}: results or metric changed")


if __name__ == "__main__":
    main()
