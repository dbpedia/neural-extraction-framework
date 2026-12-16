"""Offline tests for the node_4_judge rollback and literal-formatting fixes.

No network, no Redis, no LLM calls. Runs through the real extract_all_triples()
and compiled LangGraph with stubbed LLM verdicts, surface index, and SPARQL.

Bugs covered:
  1. Unconditional rollback on APPROVED verdicts silently undid Judge-requested
     ADJUST_PREDICATE fixes (100% of the time under USE_LOCAL_INDEX=True, where
     local candidates carry no types so retry 1 gets the exact same score and
     strict `>` keeps retry 0's rejected predicate in best_triple_so_far), as
     well as ADJUST_MATH and RE_SEARCH fixes whose math score did not strictly
     exceed retry 0's rejected attempt.
  2. best_prev_str unconditionally wrapped best_prev['object']['uri'] in <...>,
     corrupting every datatype-predicate literal into <"..."> on retry 0 and
     causing degenerate OVERRIDE on literals to fire invalid SPARQL queries
     (e.g. ASK { <S> <P> <"3800"> }).
  3. ADJUST_PREDICATE / ADJUST_MATH did not clear best_triple_so_far, allowing
     a rejected predicate or pre-reweight imposter to resurrect on a later
     degenerate OVERRIDE (or even bypass the SPARQL gate when crossing between
     entity and literal predicates).

Run:  cd GSoC26 && USE_TF=0 PYTHONPATH=src python3 tests/test_judge_rollback.py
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
_sf = types.ModuleType("surface_index")


def _stub_lookup(mention, k=15):
    key = mention.lower().strip()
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

# Register the test predicates in the in-memory ontology tables so the test
# does not depend on cwd or parsing the full dbpedia.owl file.
_TEST_PREDS = {
    "deathCause": False,
    "deathPlace": False,
    "militaryBranch": False,
    "mission": False,
    "location": False,
    "runwayLength": True,
}
for _pid, _is_dt in _TEST_PREDS.items():
    _uri = O + _pid
    pl.ontology_vectors[_uri] = pl.embedding_model.encode(_pid)
    pl.ONTOLOGY_RULES[_uri] = {
        "domain": ["Thing"],
        "range": ["Thing"],
        "inverted": False,
        "is_datatype": _is_dt,
    }
    if _is_dt:
        pl.DATATYPE_PROPERTIES.add(_uri)


class _Resp:
    status_code = 200

    def __init__(self, boolean=True, bindings=None, docs=None):
        self._boolean = boolean
        self._bindings = bindings or []
        self._docs = docs

    def json(self):
        if self._docs is not None:
            return {"docs": self._docs}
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


def run_pipeline(sent, triple, verdicts, sf_entries=None, lookup_docs=None,
                 allowed=None, literal_preds=None, linked_pairs=None,
                 gate_default=True):
    """Run extract_all_triples() with stubbed LLM, surface_index, and SPARQL."""
    _SF_MAP.clear()
    if sf_entries:
        _SF_MAP.update({k.lower(): v for k, v in sf_entries.items()})

    lookup_map = {k.lower(): v for k, v in (lookup_docs or {}).items()}
    linked_pairs = set(linked_pairs or [])
    sparql_queries = []
    gate_calls = []

    def fake_get(url, params=None, timeout=None, headers=None):
        if url == pl.DBPEDIA_LOOKUP_URL:
            q_str = (params or {}).get("query", "").lower().strip()
            return _Resp(docs=list(lookup_map.get(q_str, [])))
        q = (params or {}).get("query", "")
        sparql_queries.append(q)
        if "SELECT DISTINCT ?s ?o" in q:
            bindings = [
                {"s": {"value": s}, "o": {"value": o}}
                for (s, o) in linked_pairs
                if f"<{s}>" in q and f"<{o}>" in q
            ]
            return _Resp(True, bindings)
        if "wikiPageWikiLink" in q:
            return _Resp(False)
        if '<"' in q:
            # Syntactically invalid SPARQL URI containing quotes.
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
    pl.USE_LOCAL_INDEX = not bool(lookup_docs)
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
            literal_predicates=literal_preds,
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

    return out, gate_calls, sparql_queries


results = []


def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")


print("== 1. ADJUST_PREDICATE then APPROVED (USE_LOCAL_INDEX=True tie score) ==")
out, _, _ = run_pipeline(
    "Anders Celsius died in Uppsala.",
    {"subject": "Anders Celsius", "predicate": "deathCause", "object": "Uppsala"},
    verdicts=[
        _verdict("ADJUST_PREDICATE", suggested_predicate=O + "deathPlace"),
        _verdict("APPROVED"),
    ],
    allowed=["deathCause", "deathPlace"],
)
check(
    "keeps Judge-approved deathPlace predicate",
    out["triples"],
    [{"sub": "Anders_Celsius", "rel": "deathPlace", "obj": "Uppsala"}],
)

print("== 2. ADJUST_MATH then APPROVED (reweighted target scores lower than retry-0 imposter) ==")
out, _, _ = run_pipeline(
    "Chester Nimitz commanded Pacific aircraft carriers and submarines in the United States maritime fleet.",
    {"subject": "Chester Nimitz", "predicate": "militaryBranch", "object": "United States"},
    lookup_docs={
        "chester nimitz": [{
            "resource": [R + "Chester_W._Nimitz"],
            "label": ["Chester W. Nimitz"],
            "comment": ["Chester William Nimitz was a fleet admiral of the United States Navy."],
            "type": [], "typeName": [],
        }],
        "united states": [
            {
                "resource": [R + "United_States"],
                "label": ["United States"],
                "comment": ["SS United States is a retired luxury ocean liner built in 1952."],
                "type": [], "typeName": [],
            },
            {
                "resource": [R + "United_States_Navy"],
                "label": ["United States Navy"],
                "comment": ["The United States Navy is the maritime service branch of the United States armed forces operating Pacific aircraft carriers and submarines."],
                "type": [], "typeName": [],
            },
        ],
    },
    verdicts=[
        _verdict(
            "ADJUST_MATH",
            target_uri=R + "United_States_Navy",
            imposter_uri=R + "United_States",
        ),
        _verdict("APPROVED"),
    ],
    allowed=["militaryBranch"],
)
check(
    "keeps Judge-approved United_States_Navy after ADJUST_MATH",
    out["triples"],
    [{"sub": "Chester_W._Nimitz", "rel": "militaryBranch", "obj": "United_States_Navy"}],
)

print("== 3. RE_SEARCH then APPROVED (refined entity scores lower than retry-0 direct-linked candidate) ==")
out, _, _ = run_pipeline(
    "Alan Shepard commanded the Apollo 14 command module.",
    {"subject": "Alan Shepard", "predicate": "mission", "object": "Apollo 14"},
    sf_entries={
        "alan shepard": [("Alan_Shepard", 1.0)],
        "apollo 14": [("Apollo_14", 1.0)],
        "apollo 14 command module": [("Apollo_14_Command_Module", 1.0)],
    },
    verdicts=[
        _verdict(
            "RE_SEARCH",
            new_subject_query="Alan Shepard",
            new_object_query="Apollo 14 command module",
        ),
        _verdict("APPROVED"),
    ],
    allowed=["mission"],
    linked_pairs={(R + "Alan_Shepard", R + "Apollo_14")},
)
check(
    "keeps Judge-approved RE_SEARCH candidate despite lower math score",
    out["triples"],
    [{"sub": "Alan_Shepard", "rel": "mission", "obj": "Apollo_14_Command_Module"}],
)

print("== 4. Literal-object triple APPROVED on retry 0 has no <\"...\"> corruption ==")
out, gate_calls, _ = run_pipeline(
    "Abilene Regional Airport has a runway length of 3800.",
    {"subject": "Abilene Regional Airport", "predicate": "runwayLength", "object": "3800"},
    verdicts=[_verdict("APPROVED")],
    allowed=["runwayLength"],
    literal_preds={"runwayLength"},
)
check(
    "final_triple uses bare quoted literal, not <\"3800\">",
    out["results"][0]["final_triple"],
    f'<{R}Abilene_Regional_Airport> <{O}runwayLength> "3800"',
)
check("literal APPROVED skips SPARQL URI gate", len(gate_calls), 0)

print("== 5. Literal-object triple on degenerate OVERRIDE skips SPARQL gate and stays unbracketed ==")
out, gate_calls, queries = run_pipeline(
    "Abilene Regional Airport has a runway length of 3800.",
    {"subject": "Abilene Regional Airport", "predicate": "runwayLength", "object": "3800"},
    verdicts=[_verdict("OVERRIDE", winning_triple_string="")],
    allowed=["runwayLength"],
    literal_preds={"runwayLength"},
)
check(
    "degenerate OVERRIDE final_triple has bare quoted literal",
    out["results"][0]["final_triple"],
    f'<{R}Abilene_Regional_Airport> <{O}runwayLength> "3800"',
)
check("degenerate OVERRIDE literal skips SPARQL URI gate", len(gate_calls), 0)
check(
    "no malformed <\"...\"> SPARQL query sent",
    [q for q in queries if '<"' in q],
    [],
)
check(
    "degenerate OVERRIDE literal triple is emitted",
    out["triples"],
    [{"sub": "Abilene_Regional_Airport", "rel": "runwayLength", "obj": "3800.0"}],
)

print("== 6. ADJUST_PREDICATE from entity predicate -> datatype predicate ==")
out, gate_calls, _ = run_pipeline(
    "Abilene Regional Airport has a runway length of 3800.",
    {"subject": "Abilene Regional Airport", "predicate": "location", "object": "3800"},
    sf_entries={
        "abilene regional airport": [("Abilene_Regional_Airport", 1.0)],
        "3800": [("3800", 1.0)],
    },
    verdicts=[
        _verdict("ADJUST_PREDICATE", suggested_predicate=O + "runwayLength"),
        _verdict("APPROVED"),
    ],
    allowed=["location", "runwayLength"],
    literal_preds={"runwayLength"},
    linked_pairs={(R + "Abilene_Regional_Airport", R + "3800")},
)
check(
    "emits literal runwayLength instead of reverting to entity location",
    out["triples"],
    [{"sub": "Abilene_Regional_Airport", "rel": "runwayLength", "obj": "3800.0"}],
)
check(
    "final_triple is clean literal runwayLength",
    out["results"][0]["final_triple"],
    f'<{R}Abilene_Regional_Airport> <{O}runwayLength> "3800"',
)

print("== 7. ADJUST_PREDICATE followed by degenerate OVERRIDE does not resurrect rejected predicate ==")
out, _, _ = run_pipeline(
    "Anders Celsius died in Uppsala.",
    {"subject": "Anders Celsius", "predicate": "deathCause", "object": "Uppsala"},
    verdicts=[
        _verdict("ADJUST_PREDICATE", suggested_predicate=O + "deathPlace"),
        _verdict("OVERRIDE", winning_triple_string=""),
    ],
    allowed=["deathCause", "deathPlace"],
)
check(
    "degenerate OVERRIDE after ADJUST_PREDICATE keeps deathPlace",
    out["triples"],
    [{"sub": "Anders_Celsius", "rel": "deathPlace", "obj": "Uppsala"}],
)

print("== 8. Regression: RE_SEARCH drift ending in degenerate OVERRIDE still rolls back ==")
out, gate_calls, _ = run_pipeline(
    "Alan Shepard commanded the Apollo 14 command module.",
    {"subject": "Alan Shepard", "predicate": "mission", "object": "Apollo 14"},
    sf_entries={
        "alan shepard": [("Alan_Shepard", 1.0)],
        "apollo 14": [("Apollo_14", 1.0)],
        "apollo 14 command module": [("Apollo_14_Command_Module", 1.0)],
    },
    verdicts=[
        _verdict(
            "RE_SEARCH",
            new_subject_query="Alan Shepard",
            new_object_query="Apollo 14 command module",
        ),
        _verdict("OVERRIDE", winning_triple_string=""),
    ],
    allowed=["mission"],
    linked_pairs={(R + "Alan_Shepard", R + "Apollo_14")},
)
check(
    "RE_SEARCH drift + degenerate OVERRIDE still rolls back to higher-scoring retry 0",
    out["triples"],
    [{"sub": "Alan_Shepard", "rel": "mission", "obj": "Apollo_14"}],
)
check("rolled-back entity triple still passes through SPARQL gate", len(gate_calls), 1)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
