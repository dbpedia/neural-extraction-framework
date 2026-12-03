"""Offline tests for issue #78: /extract response format + per-triple status.

Covers:
  1. verify_override_schema records the accepting gate tier in `tier_out`
     (return values unchanged — see test_gate_patches.py for those).
  2. _gate_status maps every tier to the documented status vocabulary
     ("verified" / "faithful-unverified").
  3. POST /extract returns {"triples": [{sub, rel, obj, status}, ...]} — a
     LIST, not the full pipeline dict — and stays quiet (verbose=False).
  4. GraphState declares `gate_tier`: a real StateGraph probe shows an
     undeclared node-returned key is silently dropped by LangGraph, so
     the tier would never reach extract_all_triples (CodeRabbit review
     of PR #87, confirmed 2026-12-03 on langgraph 1.2.24).
  5. Post-gate identity change downgrades the status: when a restore
     rewrites the emitted subject/object away from the URIs the gate
     checked (e.g. redirect -> mention form), the triple is
     faithful-unverified even at tier1 (CodeRabbit review of PR #87).
  6. The pipeline's import-time Redis auto-boot is stubbed before the
     import (CodeRabbit review of PR #87, 2026-12-03): importing the
     module in this offline test cannot start a redis-server process
     that would outlive the run.

No network, no LLM, no Redis: SPARQL answers, the surface-form index and
the triple graph are all stubbed, and the import-time Redis auto-boot is
stubbed too (see below). The sentence-transformer model still
loads at import (cached).

Run:  USE_TF=0 HF_HUB_OFFLINE=1 PYTHONPATH=../src:../deploy python3 test_extract_endpoint.py
"""
import contextlib
import io
import os
import subprocess
import sys
from unittest import mock

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("OPENROUTER_API_KEY", "dummy")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# The pipeline probes Redis at import time and, when nothing answers on
# localhost, launches `redis-server` via subprocess.Popen — keeping no
# handle, so the server would outlive the test run (CodeRabbit review of
# PR #87, 2026-12-03). Stub Popen before the import so this offline test
# can neither start a server nor contact one; the stub records the
# attempt so the check below can prove the auto-boot path was
# intercepted. `serve` re-imports the pipeline, but it is already in
# sys.modules by then, so the import-time probe runs exactly once, here.
_popen_patch = mock.patch("subprocess.Popen")
_mock_popen = _popen_patch.start()
try:
    import autonomous_pipeline_v13 as pl
finally:
    _popen_patch.stop()
import surface_index
import serve
from fastapi.testclient import TestClient
from langgraph.graph import StateGraph, END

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


print("== Import-time Redis auto-boot is stubbed (PR #87 review) ==")
check("no live Redis in the offline test", pl.REDIS_AVAILABLE, False)
if _mock_popen.call_args_list:
    check("auto-boot Popen intercepted (redis-server, first probe port)",
          _mock_popen.call_args_list[0].args[0],
          ["redis-server", "--port", str(pl.REDIS_PORTS[0]),
           "--bind", "127.0.0.1"])
else:
    print("  (note: auto-boot path not reached — no Popen call recorded)")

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

print("== GraphState declares gate_tier (PR #87 review) ==")
check("gate_tier in GraphState annotations",
      "gate_tier" in pl.GraphState.__annotations__, True)


def _minimal_state():
    return {"original_sentence": "s", "sentence": "s",
            "raw_subject": "", "raw_predicate": "", "raw_object": "",
            "subject_candidates": [], "object_candidates": [],
            "scored_subjects": [], "scored_objects": [], "top_5_triples": [],
            "validation_status": "", "final_triple": None,
            "feedback_instruction": None, "retry_count": 0,
            "math_weights": None, "suggested_predicate": None,
            "best_triple_so_far": None, "best_score_so_far": None,
            "origin_subject": None, "origin_object": None,
            "extracted_triples": None}


def _tier_node(state):
    return {"validation_status": "APPROVED",
            "final_triple": "<x> <y> <z>", "retry_count": 1,
            "gate_tier": "tier1"}


_probe = StateGraph(pl.GraphState)
_probe.add_node("n", _tier_node)
_probe.set_entry_point("n")
_probe.add_edge("n", END)
check("real StateGraph preserves node-returned gate_tier",
      _probe.compile().invoke(_minimal_state()).get("gate_tier"), "tier1")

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


def run_endpoint(extracted, gate_tier, final_triple=None):
    """POST /extract with stubbed Nodes 0/1 and stubbed triple graph."""
    orig_n0, orig_n1, orig_graph = (
        pl.node_0_preprocessor, pl.node_1_extractor, pl.compiled_triple_graph)
    pl.node_0_preprocessor = lambda st: {"sentence": st["sentence"]}
    pl.node_1_extractor = lambda st: {"extracted_triples": extracted}
    pl.compiled_triple_graph = _FakeGraph({
        "validation_status": "APPROVED",
        "final_triple": final_triple or (
            "<http://dbpedia.org/resource/Berlin> "
            "<http://dbpedia.org/ontology/capital> "
            "<http://dbpedia.org/resource/Germany>"),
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

print("== Post-gate identity change downgrades status (PR #87 review) ==")
# The gate checked <Abraham_Ribicoff>; the middle-initial restore rewrites
# the emitted subject to Abraham_A._Ribicoff — a different URI the gate
# never checked — so the triple must NOT read as verified at tier1.
RIBICOFF = ("<http://dbpedia.org/resource/Abraham_Ribicoff> "
            "<http://dbpedia.org/ontology/birthPlace> "
            "<http://dbpedia.org/resource/New_York>")
rib = [{"subject": "Abraham A. Ribicoff", "predicate": "birthPlace",
        "object": "New York"}]
status, body, out = run_endpoint(rib, "tier1", RIBICOFF)
check("tier1 + restored middle initial -> faithful-unverified",
      (status, body),
      (200, {"triples": [{"sub": "Abraham_A._Ribicoff", "rel": "birthPlace",
                          "obj": "New_York",
                          "status": "faithful-unverified"}]}))
# Control: same checked URIs, no restore fires -> verified stands.
rib_plain = [{"subject": "Abraham Ribicoff", "predicate": "birthPlace",
              "object": "New York"}]
status, body, out = run_endpoint(rib_plain, "tier1", RIBICOFF)
check("tier1 + unchanged identity -> verified",
      (status, body),
      (200, {"triples": [{"sub": "Abraham_Ribicoff", "rel": "birthPlace",
                          "obj": "New_York", "status": "verified"}]}))
# The results entry keeps the recorded tier (for the Databus/RDF export)
# and flags the identity change, so downstream consumers can tell the
# downgrade apart from a genuinely unverified gate result.
orig_n0, orig_n1, orig_graph = (
    pl.node_0_preprocessor, pl.node_1_extractor, pl.compiled_triple_graph)
pl.node_0_preprocessor = lambda st: {"sentence": st["sentence"]}
pl.node_1_extractor = lambda st: {"extracted_triples": rib}
pl.compiled_triple_graph = _FakeGraph({
    "validation_status": "APPROVED", "final_triple": RIBICOFF,
    "gate_tier": "tier1", "scored_objects": [],
})
try:
    with contextlib.redirect_stdout(io.StringIO()):
        _full = pl.extract_all_triples("Abraham A. Ribicoff was born in "
                                       "New York.", verbose=False)
finally:
    pl.node_0_preprocessor, pl.node_1_extractor = orig_n0, orig_n1
    pl.compiled_triple_graph = orig_graph
check("results entry keeps tier1 + flags identity_changed",
      (_full["results"][0]["gate_tier"],
       _full["results"][0]["identity_changed"]), ("tier1", True))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
