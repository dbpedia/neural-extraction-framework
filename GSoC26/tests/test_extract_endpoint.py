"""Offline tests for issue #78: /extract response format + per-triple status.

Covers:
  1. verify_override_schema records the accepting gate tier in `tier_out`
     (return values unchanged — see test_gate_patches.py for those).
  2. _gate_status maps every tier to the documented status vocabulary
     ("verified" / "faithful-unverified").
  3. POST /extract returns {"triples": [{sub, rel, obj, status}, ...]} — a
     LIST, not the full pipeline dict — and stays quiet (verbose=False).

No network, no LLM, no Redis: SPARQL answers, the surface-form index and
the triple graph are all stubbed. The sentence-transformer model still
loads at import (cached).

Run:  USE_TF=0 HF_HUB_OFFLINE=1 PYTHONPATH=../src:../deploy python3 test_extract_endpoint.py
"""
import contextlib
import io
import os
import sys
from unittest import mock

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("OPENROUTER_API_KEY", "dummy")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import autonomous_pipeline_v13 as pl
import surface_index
import serve
from fastapi.testclient import TestClient

SUB = "http://dbpedia.org/resource/SUBJ_ENTITY"
PRED = "http://dbpedia.org/ontology/somePred"
OBJ = "http://dbpedia.org/resource/OBJJ_ENTITY"
RULE = {"range": ["Place", "Agent"]}

# Query fragments (unambiguous substrings of the queries the gate builds)
EXACT = f"<{SUB}> <{PRED}> <{OBJ}>"
INVERTED = f"<{OBJ}> <{PRED}> <{SUB}>"
SUB_EXISTS = f"<{SUB}> ?p ?o"
OBJ_EXISTS = f"<{OBJ}> ?p ?o"


class _Resp:
    status_code = 200

    def __init__(self, b):
        self._b = b

    def json(self):
        return {"boolean": self._b}


def make_fake_get(truths):
    """truths: ordered list of (substring, bool). First match wins, else False."""
    def fake_get(url, params=None, timeout=None, headers=None):
        q = (params or {}).get("query", "")
        for frag, val in truths:
            if frag in q:
                return _Resp(val)
        return _Resp(False)
    return fake_get


def raising_get(*a, **k):
    raise ConnectionError("endpoint unreachable (stubbed)")


def run_gate(truths=None, any_relation=False, get=None, index_hit=False):
    """Call the gate with stubbed SPARQL; return (verdict, tier)."""
    orig_get, orig_rel, orig_lookup = (
        pl.requests.get, pl.check_any_relation, surface_index.lookup)
    pl.requests.get = get if get is not None else make_fake_get(truths or [])
    pl.check_any_relation = lambda *a, **k: any_relation
    surface_index.lookup = (lambda mention, k=5: [("OBJJ_ENTITY", 0.9)]
                            if index_hit else [])
    tier_out = {}
    try:
        # The gate retries with sleeps on failure; stub them out so the
        # unreachable-endpoint case stays fast.
        with mock.patch("time.sleep", lambda *a, **k: None):
            verdict = pl.verify_override_schema(SUB, PRED, OBJ, RULE, tier_out)
        return verdict, tier_out.get("tier")
    finally:
        pl.requests.get, pl.check_any_relation = orig_get, orig_rel
        surface_index.lookup = orig_lookup


results = []


def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")


print("== Gate tier recording (return values unchanged) ==")
check("tier1 exact ASK", run_gate([(EXACT, True)]), (True, "tier1"))
check("tier1-inverted swap", run_gate([(EXACT, False), (INVERTED, True)]),
      ("INVERTED", "tier1-inverted"))
asym = [(EXACT, False), (INVERTED, False),
        (SUB_EXISTS, True), (OBJ_EXISTS, True)]
check("tier1.5 any-relation", run_gate(asym, any_relation=True), (True, "tier1.5"))
check("tier2 faithful accept", run_gate(asym), (True, "tier2"))
miss_obj = [(EXACT, False), (INVERTED, False),
            (SUB_EXISTS, True), (OBJ_EXISTS, False)]
check("literal-demoted (OBJ_MISSING)", run_gate(miss_obj), ("OBJ_MISSING", "literal-demoted"))
check("index-gap accept", run_gate(miss_obj, index_hit=True), (True, "index-gap"))
check("unknown (endpoint unreachable)", run_gate(get=raising_get), (True, "unknown"))
check("rejected (both absent)", run_gate(
    [(EXACT, False), (INVERTED, False), (SUB_EXISTS, False), (OBJ_EXISTS, False)]),
    (False, "rejected"))
# tier_out is optional: no dict given must not raise and must not change verdicts.
_orig_get = pl.requests.get
pl.requests.get = make_fake_get([(EXACT, True)])
try:
    _no_tier_verdict = pl.verify_override_schema(SUB, PRED, OBJ, RULE)
finally:
    pl.requests.get = _orig_get
check("no tier_out still returns True", _no_tier_verdict, True)

print("== _gate_status mapping ==")
check("tier1 -> verified", pl._gate_status("tier1"), "verified")
check("tier1-inverted -> verified", pl._gate_status("tier1-inverted"), "verified")
check("tier1.5 -> faithful-unverified", pl._gate_status("tier1.5"), "faithful-unverified")
check("tier1.6-inverted -> faithful-unverified",
      pl._gate_status("tier1.6-inverted"), "faithful-unverified")
check("tier2 -> faithful-unverified", pl._gate_status("tier2"), "faithful-unverified")
check("index-gap -> faithful-unverified", pl._gate_status("index-gap"), "faithful-unverified")
check("unknown -> faithful-unverified", pl._gate_status("unknown"), "faithful-unverified")
check("literal -> faithful-unverified", pl._gate_status("literal"), "faithful-unverified")
check("literal-demoted -> faithful-unverified",
      pl._gate_status("literal-demoted"), "faithful-unverified")
check("None -> faithful-unverified", pl._gate_status(None), "faithful-unverified")


class _FakeGraph:
    """Stand-in for the compiled LangGraph: returns one canned Node-4 output."""
    def __init__(self, payload):
        self.payload = payload

    def invoke(self, state):
        return dict(self.payload)


def run_endpoint(extracted, gate_tier):
    """POST /extract with stubbed Nodes 0/1 and stubbed triple graph."""
    orig_n0, orig_n1, orig_graph = (
        pl.node_0_preprocessor, pl.node_1_extractor, pl.compiled_triple_graph)
    pl.node_0_preprocessor = lambda st: {"sentence": st["sentence"]}
    pl.node_1_extractor = lambda st: {"extracted_triples": extracted}
    pl.compiled_triple_graph = _FakeGraph({
        "validation_status": "APPROVED",
        "final_triple": "<http://dbpedia.org/resource/Berlin> "
                        "<http://dbpedia.org/ontology/capital> "
                        "<http://dbpedia.org/resource/Germany>",
        "gate_tier": gate_tier,
        "scored_objects": [],
    })
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            resp = TestClient(serve.app).post(
                "/extract", json={"text": "Berlin is the capital of Germany."})
        return resp.status_code, resp.json(), buf.getvalue()
    finally:
        pl.node_0_preprocessor = orig_n0
        pl.node_1_extractor = orig_n1
        pl.compiled_triple_graph = orig_graph


print("== /extract endpoint ==")
one = [{"subject": "Berlin", "predicate": "capital", "object": "Germany"}]
status, body, out = run_endpoint(one, "tier1")
check("tier1 triple -> 200 + verified list",
      (status, body),
      (200, {"triples": [{"sub": "Berlin", "rel": "capital",
                          "obj": "Germany", "status": "verified"}]}))
check("verbose=False: no trace printed", ("SENTENCE:" in out, "KEPT" in out),
      (False, False))

status, body, out = run_endpoint(one, "tier2")
check("tier2 triple -> faithful-unverified",
      (status, body),
      (200, {"triples": [{"sub": "Berlin", "rel": "capital",
                          "obj": "Germany", "status": "faithful-unverified"}]}))

status, body, out = run_endpoint([], "tier1")
check("empty extraction -> empty list", (status, body), (200, {"triples": []}))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
