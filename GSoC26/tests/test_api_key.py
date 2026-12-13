"""Offline tests for the lazy OpenRouter API key lookup (no network, no LLM).

Importing the pipeline must never prompt for the key or block on stdin; the
key is resolved on the first LLM call by get_openrouter_api_key().

Run:  USE_TF=0 python3 -m pytest test_api_key.py
"""
import os
import sys
import time
import subprocess

import pytest

os.environ.setdefault("USE_TF", "0")
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)

import autonomous_pipeline_v13 as pl


class _Stream:
    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        return self._tty

    def write(self, s):
        return len(s)

    def flush(self):
        pass


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(pl, "OPENROUTER_API_KEY", None)


def _set_tty(monkeypatch, tty):
    monkeypatch.setattr(sys, "stdin", _Stream(tty))
    monkeypatch.setattr(sys, "stdout", _Stream(tty))


def _no_prompt(*args, **kwargs):
    raise AssertionError("getpass must not be called")


def test_env_var_is_used(no_key, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    monkeypatch.setattr(pl.getpass, "getpass", _no_prompt)
    assert pl.get_openrouter_api_key() == "sk-or-env"


def test_no_tty_raises_clear_error(no_key, monkeypatch):
    _set_tty(monkeypatch, False)
    monkeypatch.setattr(pl.getpass, "getpass", _no_prompt)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        pl.get_openrouter_api_key()


def test_tty_prompts_once_and_caches(no_key, monkeypatch):
    _set_tty(monkeypatch, True)
    calls = []
    monkeypatch.setattr(pl.getpass, "getpass", lambda prompt="": calls.append(prompt) or "sk-or-typed")
    assert pl.get_openrouter_api_key() == "sk-or-typed"
    assert pl.get_openrouter_api_key() == "sk-or-typed"
    assert len(calls) == 1


def test_make_llm_without_key_raises(no_key, monkeypatch):
    _set_tty(monkeypatch, False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
        pl._make_llm()


@pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")
def test_import_does_not_prompt_on_a_terminal():
    """Import with no key and a real terminal attached: must finish, not prompt."""
    import pty
    import select

    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    env["USE_TF"] = "0"
    env["PYTHONPATH"] = SRC
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, "-c", "import autonomous_pipeline_v13; print('IMPORT_DONE')"],
        stdin=slave, stdout=slave, stderr=slave, env=env, cwd=SRC,
    )
    os.close(slave)
    out = b""
    deadline = time.time() + 300
    try:
        while time.time() < deadline and proc.poll() is None:
            ready, _, _ = select.select([master], [], [], 1)
            if ready:
                try:
                    out += os.read(master, 4096)
                except OSError:
                    break
        try:
            proc.wait(timeout=max(0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            proc.kill()
            pytest.fail("import blocked (still running after 300s)")
        while True:
            ready, _, _ = select.select([master], [], [], 0.2)
            if not ready:
                break
            try:
                chunk = os.read(master, 4096)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
    finally:
        os.close(master)
    text = out.decode(errors="replace")
    assert "OpenRouter API key" not in text
    assert "IMPORT_DONE" in text
