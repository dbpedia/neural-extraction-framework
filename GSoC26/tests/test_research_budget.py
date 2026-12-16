"""Offline tests for the RE_SEARCH budget and router alignment fixes.

No network, no Redis, no LLM calls. Runs through the real extract_all_triples()
and compiled LangGraph with stubbed LLM verdicts, surface index, and SPARQL.

Bugs covered:
  1. autonomous_router checked total `retry_count <= MAX_RESEARCH_PER_TRIPLE`
     instead of tracking `RE_SEARCH` count separately, so a single retry-0
     ADJUST_PREDICATE or ADJUST_MATH starved RE_SEARCH on retry 1 and exited
     the graph with non-terminal `status="RE_SEARCH"` (silently dropping the
     triple even though 0 RE_SEARCHes had executed).
  2. Once the RE_SEARCH budget was exhausted (`research_count >=
     MAX_RESEARCH_PER_TRIPLE`), node_4_judge still allowed RE_SEARCH (directly,
     via SPARQL gate bounce-back, via ADJUST_MATH escalation, or via
     predicate-lock downgrade) at `current_retry == 1`, causing
     autonomous_router to terminate with non-terminal `status="RE_SEARCH"` and
     silently drop valid triples (or emit `"RE_SEARCH"` instead of terminal
     `"REJECTED_BY_SPARQL"`).

Run:  cd GSoC26 && USE_TF=0 OPENROUTER_API_KEY=offline-test PYTHONPATH=src python3 tests/test_research_budget.py
"""
import os
import subprocess
import sys
import types
from unittest import mock

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("OPENROUTER_API_KEY", "offline-test")

# Stub surface_index so no Redis server is required.
_SF_MAP = {}
_LOOKUP_LOG = []
_sf = types.ModuleType("surface_index")


def _stub_lookup(mention, k=15):
    key = mention.lower().strip()
    _LOOKUP_LOG.append(mention)
    if key in _SF_MAP:
        return list(_SF_MAP[key])[:k]
    return [(mention.strip().replace(" ", "_"), 1.0)]


_sf.lookup = _stub_lookup
sys.modules["surface_index"] = _sf

# Prevent import-time Redis probing and redis-server auto-boot in offline tests.
_real_popen = subprocess.Popen


def _block_redis_server_popen(cmd, *args, **kwargs):
    prog = cmd[0] if isinstance(cmd, (list, tuple)) and cmd else str(cmd)
    if "redis-server" in str(prog):
        raise AssertionError(f"Offline test must not launch redis-server: {cmd!r}")
    return _real_popen(cmd, *args, **kwargs)


_saved_redis_host = os.environ.get("REDIS_HOST")
os.environ["REDIS_HOST"] = "offline-test.invalid"
try:
    with mock.patch("redis.Redis", side_effect=ConnectionError("offline test")), \
         mock.patch("subprocess.Popen", side_effect=_block_redis_server_popen):
        import autonomous_pipeline_v13 as pl
finally:
    if _saved_redis_host is None:
        os.environ.pop("REDIS_HOST", None)
    else:
        os.environ["REDIS_HOST"] = _saved_redis_host

assert not pl.REDIS_AVAILABLE and pl.redis_client is None, "Offline test must not connect to Redis"

R = "http://dbpedia.org/resource/"
O = "http://dbpedia.org/ontology/"

for _pid in ("location", "mission"):
    _uri = O + _pid
    pl.ontology_vectors[_uri] = pl.embedding_model.encode(_pid)
    pl.ONTOLOGY_RULES[_uri] = {
        "domain": ["Thing"],
        "range": ["Thing"],
        "inverted": False,
        "is_datatype": False,
    }


class _Resp:
    status_code = 200

    def __init__(self, boolean=True, bindings=None):
        self._boolean = boolean
        self._bindings = bindings or []

    def json(self):
        return {"boolean": self._boolean, "results": {"bindings": self._bindings}}


def _verdict(status, **kwargs):
    base = {
        "status": status,
        "feedback_instruction": f"stub {status}",
        "target_uri": "",
        "imposter_uri": "",
        "suggested_predicate": "",
        "new_subject_query": "",
        "new_object_query": "",
        "winning_triple_string": "",
    }
    base.update(kwargs)
    return base


def run_pipeline(sent, triple, verdicts, sf_entries=None, allowed=None,
                 gate_truths=None, gate_default=True):
    """Run extract_all_triples() with stubbed LLM, surface_index, and SPARQL."""
    _SF_MAP.clear()
    _LOOKUP_LOG.clear()
    if sf_entries:
        _SF_MAP.update({k.lower(): v for k, v in sf_entries.items()})

    gate_calls = []

    def fake_get(url, params=None, timeout=None, headers=None):
        q = (params or {}).get("query", "")
        if "SELECT DISTINCT ?s ?o" in q:
            return _Resp(True, [])
        if "wikiPageWikiLink" in q:
            return _Resp(False)
        if gate_truths is not None:
            for frag, val in gate_truths:
                if frag in q:
                    return _Resp(val)
            return _Resp(False)
        return _Resp(gate_default)

    real_gate = pl.verify_override_schema

    def counting_gate(*args, **kwargs):
        res = real_gate(*args, **kwargs)
        gate_calls.append((args[:3], res))
        return res

    verdict_iter = iter(verdicts)

    def fake_invoke(chain, payload, fallback, label="", max_attempts=3):
        return dict(next(verdict_iter, verdicts[-1]))

    saved = (
        pl.USE_LOCAL_INDEX,
        pl.REDIS_AVAILABLE,
        pl.requests.get,
        pl.verify_override_schema,
        pl._invoke_with_retry,
        pl.node_0_preprocessor,
        pl.node_1_extractor,
    )
    pl.USE_LOCAL_INDEX = True
    pl.REDIS_AVAILABLE = False
    pl.requests.get = fake_get
    pl.verify_override_schema = counting_gate
    pl._invoke_with_retry = fake_invoke
    pl.node_0_preprocessor = lambda st: {"sentence": st["original_sentence"]}
    pl.node_1_extractor = lambda st: {
        "extracted_triples": [triple],
        "raw_subject": triple["subject"],
        "raw_predicate": triple["predicate"],
        "raw_object": triple["object"],
        "origin_subject": triple["subject"],
        "origin_object": triple["object"],
    }
    try:
        out = pl.extract_all_triples(
            sent,
            allowed_predicates=allowed,
            verbose=False,
        )
    finally:
        (
            pl.USE_LOCAL_INDEX,
            pl.REDIS_AVAILABLE,
            pl.requests.get,
            pl.verify_override_schema,
            pl._invoke_with_retry,
            pl.node_0_preprocessor,
            pl.node_1_extractor,
        ) = saved

    return out, gate_calls, list(_LOOKUP_LOG)


results = []


def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")


SENT = "Alan Shepard flew on the Apollo 14 mission."
BASE_TRIPLE = {"subject": "Alan Shepard", "predicate": "location", "object": "Apollo 14 mission"}
BASE_SF = {
    "alan shepard": [("Alan_Shepard", 1.0)],
    "apollo 14 mission": [("Apollo_14_mission_patch", 1.0)],
    "apollo 14": [("Apollo_14", 1.0)],
    "apollo 14 flight": [("Apollo_14_flight_plan", 1.0)],
}

print("== 1. ADJUST_PREDICATE on retry 0 must NOT starve RE_SEARCH on retry 1 ==")
out, _, lookups = run_pipeline(
    SENT,
    BASE_TRIPLE,
    sf_entries=BASE_SF,
    verdicts=[
        _verdict("ADJUST_PREDICATE", suggested_predicate=O + "mission"),
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14"),
        _verdict("APPROVED"),
    ],
    allowed=["location", "mission"],
)
check("retry-1 RE_SEARCH actually fetched 'Apollo 14'", "Apollo 14" in lookups, True)
check("terminal status is APPROVED (not RE_SEARCH)", out["results"][0]["status"], "APPROVED")
check(
    "emits refined Apollo_14 triple",
    out["triples"],
    [{"sub": "Alan_Shepard", "rel": "mission", "obj": "Apollo_14"}],
)

print("== 2. Second RE_SEARCH after budget exhausted escalates to explicit OVERRIDE ==")
out, gate_calls, lookups = run_pipeline(
    SENT,
    {"subject": "Alan Shepard", "predicate": "mission", "object": "Apollo 14 mission"},
    sf_entries=BASE_SF,
    verdicts=[
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14"),
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14 flight"),
        # Forced-override re-ask verdict:
        _verdict("OVERRIDE", winning_triple_string=f"<{R}Alan_Shepard> <{O}mission> <{R}Apollo_14>"),
    ],
    allowed=["mission"],
)
check("second RE_SEARCH did NOT re-fetch 'Apollo 14 flight' (cap enforced)", "Apollo 14 flight" in lookups, False)
check("terminal status is OVERRIDE (not dropped as RE_SEARCH)", out["results"][0]["status"], "OVERRIDE")
check("SPARQL gate ran on escalated OVERRIDE", len(gate_calls), 1)
check(
    "emits explicit OVERRIDE triple",
    out["triples"],
    [{"sub": "Alan_Shepard", "rel": "mission", "obj": "Apollo_14"}],
)

print("== 3. Second RE_SEARCH with empty forced-override falls back to Rank 1 & runs SPARQL gate ==")
out, gate_calls, _ = run_pipeline(
    SENT,
    {"subject": "Alan Shepard", "predicate": "mission", "object": "Apollo 14 mission"},
    sf_entries=BASE_SF,
    verdicts=[
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14"),
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14 flight"),
        _verdict("OVERRIDE", winning_triple_string=""),
    ],
    allowed=["mission"],
    gate_default=True,
)
check("real entities: terminal status is OVERRIDE", out["results"][0]["status"], "OVERRIDE")
check(
    "real entities: emits Rank 1 Apollo_14 triple",
    out["triples"],
    [{"sub": "Alan_Shepard", "rel": "mission", "obj": "Apollo_14"}],
)

out_dead, gate_calls_dead, _ = run_pipeline(
    SENT,
    {"subject": "Alan Shepard", "predicate": "mission", "object": "Apollo 14 mission"},
    sf_entries=BASE_SF,
    verdicts=[
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14"),
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14 flight"),
        _verdict("OVERRIDE", winning_triple_string=""),
    ],
    allowed=["mission"],
    gate_truths=[],  # every SPARQL ASK returns False (dead URIs)
)
check("dead entities: SPARQL gate runs", len(gate_calls_dead), 1)
check("dead entities: terminal status is REJECTED_BY_SPARQL (not RE_SEARCH)", out_dead["results"][0]["status"], "REJECTED_BY_SPARQL")
check("dead entities: emits no triples", out_dead["triples"], [])

print("== 4. ADJUST_MATH missing-URI escalation after RE_SEARCH budget spent does not drop triple ==")
out, _, lookups = run_pipeline(
    SENT,
    {"subject": "Alan Shepard", "predicate": "mission", "object": "Apollo 14"},
    sf_entries={
        "alan shepard": [("Alan_Shepard", 1.0)],
        "apollo 14": [("Apollo_14", 1.0)],
        "apollo 14 mission": [("Apollo_14_mission_patch", 1.0)],
    },
    verdicts=[
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14 mission"),
        _verdict(
            "ADJUST_MATH",
            target_uri=R + "Apollo_14_(spaceflight)",
            imposter_uri=R + "Apollo_14_mission_patch",
        ),
        _verdict("OVERRIDE", winning_triple_string=f"<{R}Alan_Shepard> <{O}mission> <{R}Apollo_14>"),
    ],
    allowed=["mission"],
)
check("reaches retry-2 OVERRIDE instead of dropping as RE_SEARCH", out["results"][0]["status"], "OVERRIDE")
check(
    "emits retry-2 OVERRIDE triple",
    out["triples"],
    [{"sub": "Alan_Shepard", "rel": "mission", "obj": "Apollo_14"}],
)

print("== 5. SPARQL gate block on retry 1 after RE_SEARCH budget spent emits REJECTED_BY_SPARQL ==")
out, _, _ = run_pipeline(
    SENT,
    {"subject": "Alan Shepard", "predicate": "mission", "object": "Apollo 14 mission"},
    sf_entries=BASE_SF,
    verdicts=[
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14"),
        _verdict("APPROVED", new_object_query="Apollo 14 flight"),
    ],
    allowed=["mission"],
    gate_truths=[],  # dead URIs -> gate returns False
)
check("gate block after RE_SEARCH cap emits REJECTED_BY_SPARQL", out["results"][0]["status"], "REJECTED_BY_SPARQL")
check("gate block emits no triples", out["triples"], [])

print("== 6. Predicate-lock rejection on retry 1 after RE_SEARCH budget spent keeps faithful triple ==")
out, gate_calls, _ = run_pipeline(
    SENT,
    {"subject": "Alan Shepard", "predicate": "mission", "object": "Apollo 14 mission"},
    sf_entries=BASE_SF,
    verdicts=[
        _verdict("RE_SEARCH", new_subject_query="Alan Shepard", new_object_query="Apollo 14"),
        _verdict(
            "ADJUST_PREDICATE",
            suggested_predicate=O + "inventedFakePredicate",
            new_object_query="Apollo 14 flight",
        ),
    ],
    allowed=["mission"],
)
check("predicate-lock downgrade becomes APPROVED (not dead-end RE_SEARCH)", out["results"][0]["status"], "APPROVED")
check("SPARQL gate ran on predicate-lock APPROVED triple", len(gate_calls), 1)
check(
    "emits faithful math-derived triple",
    out["triples"],
    [{"sub": "Alan_Shepard", "rel": "mission", "obj": "Apollo_14"}],
)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
