"""Offline tests for chunked_runner.py error reporting and resume (no network,
no LLM calls, no Text2KGBench data).

The pipeline is replaced by a stub that returns the gold triples, except for
chosen sentences where it raises, the way a crash, timeout or API error would.

Run:  USE_TF=0 python3 test_chunked_runner.py      (or: pytest test_chunked_runner.py)
"""
import json, os, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)

import text2kg_harness as h

SLUG = "0_fake"
TESTS = [{"id": f"s{i}", "sent": f"Sentence number {i}."} for i in range(1, 8)]
GOLD = {t["id"]: [{"sub": f"S{i}", "rel": "rel", "obj": f"O{i}"}]
        for i, t in enumerate(TESTS, 1)}


def _patch_harness():
    """Point the harness loaders at the in-memory fake domain."""
    h.load_ontology = lambda slug: {"pids": ["rel"], "relations": {"rel": {"range": ""}}}
    h.load_test = lambda slug: list(TESTS)
    h.load_ground_truth = lambda slug: dict(GOLD)
    h.learn_quote_conventions = lambda slug: {}
    h.learn_literal_predicates = lambda slug: set()
    h.learn_predicate_aliases = lambda slug: {}
    h.learn_value_formats = lambda slug: {}
    h.retrieve_examples = lambda slug, sent: None


def _runner(fail_on=(), calls=None):
    """Load chunked_runner.py the way RUNBOOK does, with a stub pipeline."""
    by_sent = {t["sent"]: GOLD[t["id"]] for t in TESTS}
    fail_sents = {t["sent"] for t in TESTS if t["id"] in set(fail_on)}

    def extract_all_triples(sentence, **kwargs):
        if calls is not None:
            calls.append(sentence)
        if sentence in fail_sents:
            raise TimeoutError("simulated OpenRouter timeout")
        return {"triples": by_sent[sentence]}

    ns = {"extract_all_triples": extract_all_triples}
    path = os.path.join(SRC, "chunked_runner.py")
    exec(compile(open(path).read(), path, "exec"), ns)
    return ns["chunked_domain"]


def _run(fail_on=(), calls=None, **kw):
    return _runner(fail_on, calls)(SLUG, chunk_size=3, chunk_cooldown=0, **kw)


class _Env:
    """Temp cwd (results_<slug>.json is written there) and a no-op time.sleep."""
    def __enter__(self):
        self.old_cwd, self.old_sleep = os.getcwd(), time.sleep
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)
        time.sleep = lambda s: None
        _patch_harness()
        return self

    def __exit__(self, *exc):
        os.chdir(self.old_cwd)
        time.sleep = self.old_sleep
        self.tmp.cleanup()

    def saved(self):
        return json.load(open(f"results_{SLUG}.json"))


def test_clean_run_unchanged():
    with _Env() as env:
        P, R, F, rows = _run()
        assert (P, R, F) == (1.0, 1.0, 1.0)
        assert len(rows) == len(TESTS)
        assert not any("error" in r for r in env.saved())


def test_errors_are_recorded_not_hidden():
    with _Env() as env:
        P, R, F, rows = _run(fail_on=["s2", "s5"])
        # headline number still counts errored sentences as misses ...
        assert abs(F - 5 / 7) < 1e-9
        # ... but each errored row says why, in the return value and on disk
        errs = {r["id"]: r["error"] for r in env.saved() if r.get("error")}
        assert set(errs) == {"s2", "s5"}
        assert errs["s2"].startswith("TimeoutError: simulated")
        assert [r["id"] for r in rows if r.get("error")] == ["s2", "s5"]


def test_resume_skips_done_and_retries_errors():
    with _Env():
        _run(fail_on=["s2", "s5"])
        calls = []
        P, R, F, rows = _run(calls=calls, resume=True)
        # only the two errored sentences run again
        assert sorted(calls) == ["Sentence number 2.", "Sentence number 5."]
        assert F == 1.0 and len(rows) == len(TESTS)
        assert not any(r.get("error") for r in rows)


def test_error_reported_by_wrapper():
    # a wrapper like the per-sentence breaker catches the failure itself and
    # returns empty triples; if it says so via "error", the row records it
    with _Env():
        run = _runner()
        def wrapped(sentence, **kw):
            return {"triples": [], "error": "TIMEOUT (>180s)"}
        run.__globals__["extract_all_triples"] = wrapped
        _, _, F, rows = run(SLUG, chunk_size=3, chunk_cooldown=0)
        assert F == 0.0 and all(r["error"] == "TIMEOUT (>180s)" for r in rows)


def test_wrapper_error_with_triples_is_a_miss():
    # an error always counts as F1 = 0, even if the wrapper also returned triples
    with _Env():
        run = _runner()
        by_sent = {t["sent"]: GOLD[t["id"]] for t in TESTS}
        def wrapped(sentence, **kw):
            return {"triples": by_sent[sentence], "error": "partial result"}
        run.__globals__["extract_all_triples"] = wrapped
        P, R, F, rows = run(SLUG, chunk_size=3, chunk_cooldown=0)
        assert (P, R, F) == (0.0, 0.0, 0.0)
        assert all(r["error"] == "partial result" and r["pred"] == [] for r in rows)


def test_interrupted_retry_keeps_saved_errors():
    # resume retrying s2 and s5 is interrupted after s2: the saved error row
    # for s5 must still be in the file, so a later retry_errors=False keeps it
    class Stop(BaseException):
        pass
    with _Env() as env:
        _run(fail_on=["s2", "s5"])
        run = _runner()
        by_sent = {t["sent"]: GOLD[t["id"]] for t in TESTS}
        def interrupted(sentence, **kw):
            if sentence == "Sentence number 5.":
                raise Stop()          # like Ctrl-C or a killed kernel
            return {"triples": by_sent[sentence]}
        run.__globals__["extract_all_triples"] = interrupted
        try:
            run(SLUG, chunk_size=3, chunk_cooldown=0, resume=True)
        except Stop:
            pass
        saved = {r["id"]: r for r in env.saved()}
        assert "error" not in saved["s2"]           # retried and saved
        assert saved["s5"]["error"].startswith("TimeoutError")   # still there
        calls = []
        _, _, F, _ = _run(calls=calls, resume=True, retry_errors=False)
        assert calls == [] and abs(F - 6 / 7) < 1e-9


def test_resume_keep_errors():
    with _Env():
        _run(fail_on=["s2"])
        calls = []
        _, _, F, _ = _run(calls=calls, resume=True, retry_errors=False)
        assert calls == []
        assert abs(F - 6 / 7) < 1e-9


def test_resume_after_partial_file():
    # what a crash after the first chunk leaves behind
    with _Env() as env:
        _run()
        json.dump(env.saved()[:3], open(f"results_{SLUG}.json", "w"))
        calls = []
        _, _, F, rows = _run(calls=calls, resume=True)
        assert len(calls) == len(TESTS) - 3
        assert F == 1.0 and [r["id"] for r in rows] == [t["id"] for t in TESTS]


def test_no_resume_overwrites():
    with _Env():
        _run(fail_on=["s1"])
        calls = []
        _, _, F, _ = _run(calls=calls)
        assert len(calls) == len(TESTS) and F == 1.0


def test_resume_refuses_corrupt_file():
    with _Env():
        open(f"results_{SLUG}.json", "w").write("[{\"id\": \"s1\"")
        try:
            _run(resume=True)
        except ValueError as e:
            assert "resume=False" in str(e)
        else:
            raise AssertionError("corrupt results file was silently ignored")
        # the file that holds the earlier work is left as it was
        assert open(f"results_{SLUG}.json").read() == "[{\"id\": \"s1\""


if __name__ == "__main__":
    import io, contextlib
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fn()
            print(f"[PASS] {name}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
