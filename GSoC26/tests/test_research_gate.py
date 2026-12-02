"""Offline tests: every emitted triple goes through the SPARQL gate, including
one whose Judge verdict was a RE_SEARCH that could not change the query.

The LLM, the surface index and the SPARQL endpoint are stubbed, so no API key,
index or store is needed. As with the other tests here, importing the pipeline
loads the sentence-embedding model (downloaded once on first use) and runs its
usual Redis start-up probe.

Before the fix, that path turned RE_SEARCH into APPROVED after the gate block
had already run, so the triple was emitted without any KB check.

Run:  USE_TF=0 PYTHONPATH=src python3 tests/test_research_gate.py
"""
import os, sys, types
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("OPENROUTER_API_KEY", "offline-test")   # LLM calls are stubbed

# Surface index stub: every mention resolves to one candidate (no Redis).
_sf = types.ModuleType("surface_index")
_sf.lookup = lambda mention, k=15: [(mention.strip().replace(" ", "_"), 1.0)]
sys.modules["surface_index"] = _sf

import autonomous_pipeline_v13 as pl

R = "http://dbpedia.org/resource/"
SUB, OBJ = R + "Zzyzx_Nonexistent_Corp", R + "Qwertyville"
PRED = "http://dbpedia.org/ontology/location"
TRIPLE = {"subject": "Zzyzx Nonexistent Corp", "predicate": "location", "object": "Qwertyville"}
SENT = "Zzyzx Nonexistent Corp is located in Qwertyville."

# Query fragments the gate builds (see test_gate_patches.py)
EXACT      = f"<{SUB}> <{PRED}> <{OBJ}>"
INVERTED   = f"<{OBJ}> <{PRED}> <{SUB}>"
SUB_EXISTS = f"<{SUB}> ?p ?o"
OBJ_EXISTS = f"<{OBJ}> ?p ?o"


class _Resp:
    status_code = 200
    def __init__(self, b): self._b = b
    def json(self): return {"boolean": self._b, "results": {"bindings": []}}


def make_fake_get(truths):
    """truths: ordered (substring, bool); first match wins, else False."""
    def fake_get(url, params=None, timeout=None, headers=None):
        q = (params or {}).get("query", "")
        for frag, val in truths:
            if frag in q:
                return _Resp(val)
        return _Resp(False)
    return fake_get


gate_calls = []
_real_gate = pl.verify_override_schema
def _counting_gate(*a, **k):
    r = _real_gate(*a, **k)
    gate_calls.append(r)
    return r


def run(judge_status, truths):
    """Run extract_all_triples with stubbed LLM nodes and SPARQL answers."""
    verdict = {"status": judge_status, "feedback_instruction": "stub verdict",
               "target_uri": "", "imposter_uri": "", "suggested_predicate": "",
               "new_subject_query": "", "new_object_query": "", "winning_triple_string": ""}
    saved = (pl.requests.get, pl.verify_override_schema, pl._invoke_with_retry,
             pl.node_0_preprocessor, pl.node_1_extractor)
    pl.requests.get = make_fake_get(truths)
    pl.verify_override_schema = _counting_gate
    pl._invoke_with_retry = lambda chain, payload, fallback, label="", max_attempts=3: dict(verdict)
    pl.node_0_preprocessor = lambda st: {"sentence": st["original_sentence"]}
    pl.node_1_extractor = lambda st: {
        "extracted_triples": [TRIPLE], "raw_subject": TRIPLE["subject"],
        "raw_predicate": TRIPLE["predicate"], "raw_object": TRIPLE["object"],
        "origin_subject": TRIPLE["subject"], "origin_object": TRIPLE["object"]}
    gate_calls.clear()
    try:
        out = pl.extract_all_triples(SENT, allowed_predicates=["location"], verbose=False)
    finally:
        (pl.requests.get, pl.verify_override_schema, pl._invoke_with_retry,
         pl.node_0_preprocessor, pl.node_1_extractor) = saved
    return out["triples"], out["results"][0]["status"], list(gate_calls)


results = []
def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")


ABSENT = [(SUB_EXISTS, False), (OBJ_EXISTS, False)]          # dead URIs -> gate blocks
BOTH_REAL = [(SUB_EXISTS, True), (OBJ_EXISTS, True)]         # Tier 2 faithful accept
STORED_INVERTED = [(EXACT, False), (INVERTED, True)]         # inverted-exact -> swap

print("== Judge APPROVED (unchanged behaviour) ==")
triples, status, calls = run("APPROVED", ABSENT)
check("absent entities are rejected", (triples, status), ([], "REJECTED_BY_SPARQL"))

print("== Judge RE_SEARCH with no new query (the fixed path) ==")
triples, status, calls = run("RE_SEARCH", ABSENT)
check("gate runs on this path", len(calls), 1)
check("absent entities are rejected", (triples, status), ([], "REJECTED_BY_SPARQL"))

triples, status, calls = run("RE_SEARCH", BOTH_REAL)
check("real entities still accepted (faithful mode)",
      (triples, status),
      ([{"sub": "Zzyzx_Nonexistent_Corp", "rel": "location", "obj": "Qwertyville"}], "APPROVED"))

triples, status, calls = run("RE_SEARCH", STORED_INVERTED)
check("inverted-exact swap is applied on this path",
      triples, [{"sub": "Qwertyville", "rel": "location", "obj": "Zzyzx_Nonexistent_Corp"}])

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
