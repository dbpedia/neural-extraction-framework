"""Offline tests for the per-sentence circuit breaker (src/per_sentence_timeout.py).
No network, no LLM: the pipeline's extract_all_triples is replaced by a stub.

The breaker wraps extract_all_triples. With a fixed parameter list it raised
TypeError for every argument it did not list (value_formats from
run_text2kg.run_domain; predicate_aliases, value_formats, fewshot_examples from
chunked_runner), and every sentence was scored as an empty prediction.

Run:  USE_TF=0 python3 test_circuit_breaker.py
"""
import contextlib, io, os, sys, time
os.environ.setdefault("USE_TF", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
BREAKER = os.path.join(SRC, "per_sentence_timeout.py")
sys.path.insert(0, SRC)

results = []
def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")

calls = []
def stub(sentence, allowed_predicates=None, literal_predicates=None,
         predicate_ranges=None, quote_hints=None, predicate_aliases=None,
         value_formats=None, fewshot_examples=None, verbose=True):
    """Same signature as autonomous_pipeline_v13.extract_all_triples."""
    calls.append(dict(sentence=sentence, allowed_predicates=allowed_predicates,
                      quote_hints=quote_hints, predicate_aliases=predicate_aliases,
                      value_formats=value_formats, fewshot_examples=fewshot_examples,
                      verbose=verbose))
    if sentence == "SLOW":
        time.sleep(2)
    if sentence == "BOOM":
        raise RuntimeError("pipeline failure")
    return {"triples": [{"sub": "S", "rel": "r", "obj": sentence}]}

def load_breaker(ns):
    """Run the breaker cell in a namespace, as the notebook does."""
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(open(BREAKER, encoding="utf-8").read(), BREAKER, "exec"), ns)

ns = {"extract_all_triples": stub}
load_breaker(ns)
safe = ns["extract_all_triples"]

print("== every runner keyword reaches the pipeline ==")
vf = {"foundingYear": {"year_style": "padded"}}
calls.clear()
out = safe("s1", allowed_predicates=["foundingYear"], literal_predicates={"foundingYear"},
           predicate_ranges={}, quote_hints={}, predicate_aliases={"a": "b"},
           value_formats=vf, fewshot_examples=["ex"], verbose=False)
check("chunked_runner keywords: no TypeError, result returned", out["triples"][0]["obj"], "s1")
check("value_formats forwarded", calls[-1]["value_formats"], vf)
check("predicate_aliases forwarded", calls[-1]["predicate_aliases"], {"a": "b"})
check("fewshot_examples forwarded", calls[-1]["fewshot_examples"], ["ex"])

print("== defaults and positional arguments ==")
calls.clear()
safe("s2", quote_hints={})
check("verbose defaults to False (quiet), not the pipeline's True", calls[-1]["verbose"], False)
calls.clear()
safe("s3", ["birthYear"])
check("positional allowed_predicates still lands in allowed_predicates",
      calls[-1]["allowed_predicates"], ["birthYear"])
check("positional call keeps verbose=False", calls[-1]["verbose"], False)

print("== failure paths return an empty result, run continues ==")
with contextlib.redirect_stdout(io.StringIO()):
    out = safe("BOOM", value_formats=vf)
check("pipeline exception -> empty triples", out["triples"], [])
ns["_HARD_LIMIT"] = 0.2
with contextlib.redirect_stdout(io.StringIO()):
    out = safe("SLOW", value_formats=vf)
check("timeout -> empty triples", out["triples"], [])
ns["_HARD_LIMIT"] = 180

print("== re-running the cell does not wrap the wrapper ==")
load_breaker(ns)
check("original kept after re-run", ns["_orig_extract_all_triples"] is stub, True)

print("== run_text2kg.run_domain with the breaker active (needs Text2KGBench train/test) ==")
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
with contextlib.redirect_stdout(io.StringIO()):
    import run_text2kg as rt
rt.extract_all_triples = stub
load_breaker(rt.__dict__)            # breaker cell run after the runner, as documented
calls.clear()
with contextlib.redirect_stdout(io.StringIO()):
    _, _, _, rows = rt.run_domain("19_film", limit=1)
check("run_domain reached the pipeline through the breaker", len(calls), 1)
check("learned 19_film foundingYear style arrived",
      ((calls[-1]["value_formats"] or {}).get("foundingYear") or {}).get("year_style") if calls else None,
      "padded")
check("prediction not emptied by a TypeError", len(rows[0]["pred"]), 1)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
