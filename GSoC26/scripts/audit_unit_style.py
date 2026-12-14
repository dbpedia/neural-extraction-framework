#!/usr/bin/env python3
"""Offline audit: effect of the corrected "(unit)" learning on the frozen
v14-final predictions (results/final_clean). No LLM, no Redis, no network.

1. Recomputes the frozen macro F1 with the official metric
   (text2kg_harness.score_sentence / macro_average) and checks it is 0.6317.
2. Re-emits every numeric prediction whose predicate is now learned as
   "unit_bare" (train mostly writes the bare number) without its "(unit)"
   suffix, the way the patched emitter would.
3. Rescores and prints the per-domain and macro deltas.

This rescores frozen predictions; it is not a pipeline re-run. Only values of
"unit_bare" predicates change, so every other triple scores exactly as in the
frozen run. The frozen file cannot tell a unit the emitter appended from one
the LLM wrote itself; the emitter keeps the latter, so this is an upper bound
for those values.

Usage (Text2KGBench at ~/Text2KGBench or TEXT2KG_DIR set):
    python3 scripts/audit_unit_style.py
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
_UNIT_SUFFIX = re.compile(r'^(-?[\d.]+)\s*\([A-Za-z][^)]*\)$')


def reemit(t, value_formats):
    """Patched emitter rule applied to a frozen prediction."""
    if not (value_formats.get(str(t["rel"])) or {}).get("unit_bare"):
        return t
    m = _UNIT_SUFFIX.match(str(t["obj"]).strip('"'))
    return {**t, "obj": m.group(1)} if m else t


def main():
    domains = sorted(os.path.basename(p)[len("results_"):-len(".json")]
                     for p in glob.glob(os.path.join(RESULTS, "results_*.json"))
                     if "__" not in os.path.basename(p))
    before, after, changed = [], [], 0
    print(f"{'domain':26} {'F1 frozen':>9} {'F1 patched':>10} {'delta':>8}  preds changed  unit_bare pids")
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
        before.append(tuple(sum(s[i] for s in b) / len(b) for i in range(3)))
        after.append(tuple(sum(s[i] for s in a) / len(a) for i in range(3)))
        changed += n
        bare_pids = sorted(p for p, f in vf.items() if f.get("unit_bare"))
        if n or bare_pids:
            print(f"{d:26} {before[-1][2]:9.4f} {after[-1][2]:10.4f} "
                  f"{after[-1][2] - before[-1][2]:+8.4f}  {n:13}  {', '.join(bare_pids)}")
    mb, ma = h.macro_average(before)[2], h.macro_average(after)[2]
    down = [d for d, x, y in zip(domains, before, after) if y[2] < x[2]]
    print(f"\ndomains: {len(domains)}   predictions re-emitted: {changed}   domains down: {len(down)} {down}")
    print(f"macro F1 frozen : {mb:.4f}")
    print(f"macro F1 patched: {ma:.4f}  ({ma - mb:+.4f})")
    if round(mb, 4) != FROZEN_MACRO_F1:
        sys.exit(f"frozen macro F1 {mb:.4f} != {FROZEN_MACRO_F1}: results or metric changed")


if __name__ == "__main__":
    main()
