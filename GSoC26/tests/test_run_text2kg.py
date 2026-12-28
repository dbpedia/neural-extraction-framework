"""Offline unit tests for scripts/run_text2kg.py (no API key, model, or Redis)."""
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from contextlib import contextmanager, redirect_stdout

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "scripts", "run_text2kg.py")
SRC = os.path.join(ROOT, "src")


def _make_harness_stub():
    h = types.ModuleType("text2kg_harness")
    h.load_ontology = lambda slug: {
        "pids": {"birthPlace"},
        "relations": {"birthPlace": {"range": "Place"}},
    }
    h.load_test = lambda slug: [
        {"id": "1", "sent": "Alice was born in Rome."},
        {"id": "2", "sent": "Bob was born in Paris."},
    ]
    h.load_ground_truth = lambda slug: {
        "1": [{"sub": "Alice", "rel": "birthPlace", "obj": "Rome"}],
        "2": [{"sub": "Bob", "rel": "birthPlace", "obj": "Paris"}],
    }
    h.all_domains = lambda: ["demo"]
    h.score_sentence = lambda pred, gold: (
        (1.0, 1.0, 1.0) if pred == gold else (0.0, 0.0, 0.0)
    )
    h.macro_average = lambda per_d: per_d[0] if per_d else (0.0, 0.0, 0.0)
    h.learn_quote_conventions = lambda slug: {}
    return h


@contextmanager
def _stubbed_run(mod_name, pipeline_stub=None, prebind=None):
    saved_modules = {
        k: sys.modules.get(k)
        for k in ("text2kg_harness", "autonomous_pipeline_v13")
    }
    saved_path = list(sys.path)
    try:
        sys.modules["text2kg_harness"] = _make_harness_stub()
        sys.modules["autonomous_pipeline_v13"] = pipeline_stub
        spec = importlib.util.spec_from_file_location(mod_name, SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        if prebind:
            mod.__dict__.update(prebind)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.path[:] = saved_path
        for k, v in saved_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _perfect_extract(sent, **kwargs):
    if "Alice" in sent:
        return {"triples": [{"sub": "Alice", "rel": "birthPlace", "obj": "Rome"}]}
    return {"triples": [{"sub": "Bob", "rel": "birthPlace", "obj": "Paris"}]}


def test_adds_src_after_here_and_imports_real_harness_isolated():
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "TEXT2KG_DIR", "OPENROUTER_API_KEY")
    }
    code = (
        "import importlib.util, os, sys; "
        f"spec = importlib.util.spec_from_file_location('rtk_sub', {SCRIPT!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "import text2kg_harness; "
        f"here = os.path.abspath(os.path.dirname({SCRIPT!r})); "
        f"src = os.path.abspath({SRC!r}); "
        "paths = [os.path.abspath(p) for p in sys.path]; "
        "assert here in paths and src in paths; "
        "assert paths.index(here) < paths.index(src); "
        "assert os.path.dirname(os.path.abspath(text2kg_harness.__file__)) == src"
    )
    with tempfile.TemporaryDirectory() as tmp:
        env["TEXT2KG_DIR"] = tmp
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_preserves_predefined_harness_functions():
    custom_score = lambda pred, gold: (0.5, 0.5, 0.5)
    custom_quotes = lambda slug: {"title": True}
    seen = {}

    def _capture_extract(sent, **kwargs):
        seen["quote_hints"] = kwargs.get("quote_hints")
        return _perfect_extract(sent, **kwargs)

    with _stubbed_run(
        "rtk_prebind",
        prebind={
            "score_sentence": custom_score,
            "learn_quote_conventions": custom_quotes,
        },
    ) as mod:
        assert mod.score_sentence is custom_score
        dp, dr, df, rows = mod.run_domain("demo", limit=1, extractor=_capture_extract)
        assert df == 0.5 and seen["quote_hints"] == {"title": True}


def test_lazy_imports_extractor_from_pipeline():
    fake_pl = types.ModuleType("autonomous_pipeline_v13")
    calls = []

    def _fake_extract(sent, **kwargs):
        calls.append((sent, kwargs))
        return _perfect_extract(sent, **kwargs)

    fake_pl.extract_all_triples = _fake_extract
    with _stubbed_run("rtk_lazy", pipeline_stub=fake_pl) as mod:
        dp, dr, df, rows = mod.run_domain("demo", limit=1)
        assert (dp, dr, df) == (1.0, 1.0, 1.0), (dp, dr, df)
        assert len(rows) == 1 and len(calls) == 1
        assert calls[0][1]["allowed_predicates"] == {"birthPlace"}


def test_respects_namespace_extract_all_triples():
    with _stubbed_run("rtk_ns") as mod:
        mod.extract_all_triples = _perfect_extract
        dp, dr, df, rows = mod.run_domain("demo", limit=1)
        assert df == 1.0 and len(rows) == 1
        assert mod.extract_all_triples is _perfect_extract


def test_explicit_extractor_arg_overrides_namespace():
    def _boom(sent, **kwargs):
        raise AssertionError("namespace extractor should not be called")

    with _stubbed_run("rtk_arg") as mod:
        mod.extract_all_triples = _boom
        dp, dr, df, rows = mod.run_domain("demo", limit=1, extractor=_perfect_extract)
        assert df == 1.0 and len(rows) == 1


def test_missing_pipeline_raises_instead_of_scoring_zero():
    with _stubbed_run("rtk_missing") as mod:
        try:
            mod.run_domain("demo", limit=1)
        except ModuleNotFoundError:
            return
        raise AssertionError("Expected ModuleNotFoundError when extractor is unavailable")


def test_limit_none_zero_positive_and_negative():
    with _stubbed_run("rtk_limits") as mod:
        dp, dr, df, rows = mod.run_domain("demo", limit=None, extractor=_perfect_extract)
        assert len(rows) == 2 and df == 1.0

        dp, dr, df, rows = mod.run_domain("demo", limit=1, extractor=_perfect_extract)
        assert len(rows) == 1 and df == 1.0

        dp, dr, df, rows = mod.run_domain("demo", limit=0)
        assert (dp, dr, df, rows) == (0.0, 0.0, 0.0, [])

        try:
            mod.run_domain("demo", limit=-1, extractor=_perfect_extract)
        except ValueError:
            return
        raise AssertionError("Expected ValueError for negative limit")


def test_empty_test_split_runs_cleanly_without_importing_pipeline():
    with _stubbed_run("rtk_empty_split") as mod:
        mod.load_test = lambda slug: []
        dp, dr, df, rows = mod.run_domain("demo")
        assert (dp, dr, df, rows) == (0.0, 0.0, 0.0, [])


def test_all_failing_extractor_raises_runtime_error_with_repr():
    def _always_fail(sent, **kwargs):
        raise TypeError("unexpected keyword argument")

    with _stubbed_run("rtk_all_fail") as mod:
        try:
            mod.run_domain("demo", extractor=_always_fail)
        except RuntimeError as exc:
            assert isinstance(exc.__cause__, TypeError)
            assert "TypeError(" in str(exc)
            return
        raise AssertionError("Expected RuntimeError when every sentence fails")


def test_partial_failure_records_error_and_prints_count():
    def _fail_first(sent, **kwargs):
        if "Alice" in sent:
            raise RuntimeError("transient error")
        return _perfect_extract(sent, **kwargs)

    with _stubbed_run("rtk_partial_fail") as mod:
        buf = io.StringIO()
        with redirect_stdout(buf):
            dp, dr, df, rows = mod.run_domain("demo", extractor=_fail_first)
        assert len(rows) == 2 and df == 0.5
        assert "1/2 sentence(s) failed" in buf.getvalue()
        assert "RuntimeError(" in rows[0]["error"]
        assert "error" not in rows[1]


def test_error_analysis_empty_rows():
    with _stubbed_run("rtk_empty_ea") as mod:
        buf = io.StringIO()
        with redirect_stdout(buf):
            mod.error_analysis([])
        assert "sentences            : 0" in buf.getvalue()


def test_main_does_not_overwrite_existing_results_when_empty():
    with _stubbed_run("rtk_no_clobber") as mod:
        saved_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = '[{"keep": true}]'
            target = os.path.join(tmp, "results_demo.json")
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(sentinel)
            try:
                os.chdir(tmp)
                mod.main("demo", limit=0)
            finally:
                os.chdir(saved_cwd)
            with open(target, "r", encoding="utf-8") as fh:
                assert fh.read() == sentinel


def test_main_parses_cli_limit_zero_and_forwards_extractor():
    with _stubbed_run("rtk_main_cli") as mod:
        saved_argv = list(sys.argv)
        saved_cwd = os.getcwd()
        mod._in_notebook = lambda: False
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                sys.argv = ["run_text2kg.py", "demo", "0"]
                mp, mr, mf, rows = mod.main()
                assert (mp, mr, mf, rows) == (0.0, 0.0, 0.0, [])
                assert not os.path.exists(os.path.join(tmp, "results_demo.json"))

                mp, mr, mf, rows = mod.main("demo", limit=1, extractor=_perfect_extract)
                assert mf == 1.0 and len(rows) == 1
                with open(os.path.join(tmp, "results_demo.json"), "r", encoding="utf-8") as fh:
                    saved = json.load(fh)
                assert len(saved) == 1
            finally:
                sys.argv[:] = saved_argv
                os.chdir(saved_cwd)


if __name__ == "__main__":
    tests = [
        test_adds_src_after_here_and_imports_real_harness_isolated,
        test_preserves_predefined_harness_functions,
        test_lazy_imports_extractor_from_pipeline,
        test_respects_namespace_extract_all_triples,
        test_explicit_extractor_arg_overrides_namespace,
        test_missing_pipeline_raises_instead_of_scoring_zero,
        test_limit_none_zero_positive_and_negative,
        test_empty_test_split_runs_cleanly_without_importing_pipeline,
        test_all_failing_extractor_raises_runtime_error_with_repr,
        test_partial_failure_records_error_and_prints_count,
        test_error_analysis_empty_rows,
        test_main_does_not_overwrite_existing_results_when_empty,
        test_main_parses_cli_limit_zero_and_forwards_extractor,
    ]
    for fn in tests:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\n{len(tests)}/{len(tests)} passed")
