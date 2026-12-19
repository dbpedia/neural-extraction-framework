#!/usr/bin/env python3
"""Tests for the issue #67 bare-name qualifier fix in
src/autonomous_pipeline_v13.py:_context_variants.

Offline: no network, no LLM, no Redis. _context_variants and its helpers are
exec'd straight from the pipeline source (same trick as the audit script in
PR #71) so nothing from the model stack is imported.

Run from GSoC26/:  python3 tests/test_qualifier_variants.py
"""
import ast
import glob
import json
import os
import re
import sys
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
G26 = os.path.dirname(HERE)
PIPELINE = os.path.join(G26, "src", "autonomous_pipeline_v13.py")
RESULTS = os.path.join(G26, "results", "final_clean")

WANT = {"_QUAL_KIND_TRIGGERS", "_QUAL_STOPWORDS", "_REDIRECT_TIER",
        "_context_variants", "_is_bare_name_variant",
        "_bare_variant_is_redirect"}


def load_helpers():
    ns = {"re": re}
    with open(PIPELINE, encoding="utf-8") as f:
        pipeline_src = f.read()
    for node in ast.parse(pipeline_src).body:
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        else:
            names = {getattr(node, "name", None)}
        if names & WANT:
            exec(compile(ast.Module([node], []), PIPELINE, "exec"), ns)
    return ns


NS = load_helpers()
_context_variants = NS["_context_variants"]
_is_bare_name_variant = NS["_is_bare_name_variant"]
_bare_variant_is_redirect = NS["_bare_variant_is_redirect"]


class TestContextVariants(unittest.TestCase):
    def test_bare_name_generated(self):
        s = "Ardmore Airport in New Zealand serves the city of Auckland."
        self.assertIn("Ardmore Airport (New Zealand)",
                      _context_variants("Ardmore Airport", s))

    def test_kind_variants_unchanged_and_first(self):
        # Kind variants keep their order; bare-name variants are appended
        # after ALL of them, never interleaved. (The 16-cap only binds when
        # the kind loop generates 16+ variants.)
        s = "Train's hit Mermaid was released as a single in 2013."
        out = _context_variants("Mermaid", s)
        self.assertIn("Mermaid (Train song)", out)
        self.assertLessEqual(len(out), 22)  # 16 kind + up to 6 bare-name
        first_bare = next((i for i, v in enumerate(out)
                           if _is_bare_name_variant(v)), len(out))
        for v in out[:first_bare]:
            self.assertFalse(_is_bare_name_variant(v), v)
        for v in out[first_bare:]:
            self.assertTrue(_is_bare_name_variant(v), v)

    def test_empty_and_quoted_mention(self):
        self.assertEqual(_context_variants("", "some sentence"), [])
        self.assertEqual(_context_variants('"Mermaid"', "some sentence"), [])

    def test_lowercase_common_noun_not_covered(self):
        # Known limitation (#67): lowercase common nouns never reach `names`,
        # so "(icebreaker)" is not generated. Documents the gap for a
        # follow-up if the name extractor ever learns common-noun qualifiers.
        s = "The icebreaker Lenin was the first nuclear-powered icebreaker."
        self.assertNotIn("Lenin (icebreaker)",
                         _context_variants("Lenin", s))


class TestRedirectGuard(unittest.TestCase):
    def test_redirect_source_detected(self):
        # "English language (United States)" is a redirect source page: its
        # own label is the variant surface (tier 1.0) and the redirect line
        # puts American_English in the same hash at tier 0.9.
        pool = [("English_language_(United_States)", 1.0, 0.95),
                ("American_English", 0.9, 0.85)]
        self.assertTrue(_bare_variant_is_redirect(pool))

    def test_redirect_alias_only_kept(self):
        # "Democratic Party (Connecticut)" has no page of its own — only the
        # redirect target. The variant reaches the correct entity, so it
        # must NOT be dropped (the parked name-based guard dropped it).
        pool = [("Democratic_Party_of_Connecticut", 0.9, 0.85)]
        self.assertFalse(_bare_variant_is_redirect(pool))

    def test_real_disambiguated_page_kept(self):
        pool = [("Ardmore_Airport_(New_Zealand)", 1.0, 0.95)]
        self.assertFalse(_bare_variant_is_redirect(pool))

    def test_disambiguation_entry_not_a_redirect(self):
        pool = [("Mermaid_(Train_song)", 1.0, 0.95),
                ("Mermaid_(disambiguation)", 0.8, 0.7)]
        self.assertFalse(_bare_variant_is_redirect(pool))

    def test_empty_pool(self):
        self.assertFalse(_bare_variant_is_redirect([]))


# --- Frozen-sweep replay (method of the audit script in PR #71) -----------

QUAL_RE = re.compile(r"^(.*)_\(([^)]*)\)$")


def normalize_triple(sub, rel, obj):
    f = lambda x: re.sub(r"(_|\s+)", "", str(x)).lower()
    return f(sub) + f(rel) + f(obj)


def as_set(triples):
    return {normalize_triple(t["sub"], t["rel"], t["obj"]) for t in triples}


def f1(gold, pred):
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def surface(uri_local_name):
    return str(uri_local_name).replace("_", " ")


def replay():
    """Returns (missing, recoverable, reached, spurious) over the frozen
    v14-final sweep, replaying the CURRENT _context_variants."""
    def generated(mention, sentence, target):
        for v in _context_variants(mention, sentence):
            if v.lower() == target.lower():
                return v
        return None

    missing, spurious = [], []
    domains = {}
    files = sorted(f for f in glob.glob(os.path.join(RESULTS, "results_*.json"))
                   if "__" not in os.path.basename(f))
    assert files, f"no result files under {RESULTS}/"
    for path in files:
        domain = os.path.basename(path)[len("results_"):-len(".json")]
        with open(path, encoding="utf-8") as f:
            domains[domain] = json.load(f)
        for idx, row in enumerate(domains[domain]):
            gold_t, pred_t = row.get("gold", []), row.get("pred", [])
            gold, pred = as_set(gold_t), as_set(pred_t)
            sentence = row.get("sent", "")
            for gt in gold_t:
                if normalize_triple(gt["sub"], gt["rel"], gt["obj"]) in pred:
                    continue
                for field in ("sub", "obj"):
                    m = QUAL_RE.match(str(gt[field]))
                    if not m:
                        continue
                    base, qual = m.group(1), m.group(2)
                    stripped = dict(gt, **{field: base})
                    if normalize_triple(stripped["sub"], stripped["rel"],
                                        stripped["obj"]) in pred:
                        in_sentence = re.search(
                            rf"\b{re.escape(qual.replace('_', ' '))}\b",
                            sentence, re.I) is not None
                        reached = generated(surface(base), sentence,
                                            surface(gt[field])) is not None
                        missing.append((domain, idx, field, base, gt[field],
                                        qual, gt["rel"], in_sentence, reached))
            for pt in pred_t:
                correct = normalize_triple(pt["sub"], pt["rel"],
                                           pt["obj"]) in gold
                for field in ("sub", "obj"):
                    m = QUAL_RE.match(str(pt[field]))
                    if correct:
                        continue
                    if not m:
                        continue
                    stripped = dict(pt, **{field: m.group(1)})
                    if normalize_triple(stripped["sub"], stripped["rel"],
                                        stripped["obj"]) in gold:
                        via = generated(surface(m.group(1)), sentence,
                                        surface(pt[field]))
                        spurious.append((domain, idx, field, pt[field],
                                         m.group(1), pt["rel"], via))
    recoverable = [c for c in missing if c[7]]
    reached = [c for c in missing if c[8]]
    return missing, recoverable, reached, spurious


class TestFrozenReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.missing, cls.recoverable, cls.reached, cls.spurious = replay()

    def test_counts(self):
        # Audit numbers from #67, re-measured with the fixed generator:
        # 78 missed, 34 recoverable from the sentence, 36 now generated —
        # the 24 the kind variants already reached plus the 12 the bare-name
        # variants add (see test_recovered_qualifiers).
        self.assertEqual(len(self.missing), 78)
        self.assertEqual(len(self.recoverable), 34)
        self.assertEqual(len(self.reached), 36)

    def test_recovered_qualifiers(self):
        # The 12 are the New Zealand (8) + amateurs (3) + Syria (1) cases
        # the issue thread measured; (icebreaker) stays ungenerated.
        quals = Counter(c[5] for c in self.reached)
        self.assertEqual(quals["New_Zealand"], 8)
        self.assertEqual(quals["amateurs"], 3)
        self.assertEqual(quals["Syria"], 1)
        self.assertEqual(quals["icebreaker"], 0)

    def test_spurious_unchanged(self):
        # Still 7, and none of them comes from a bare-name variant — the fix
        # adds no new spurious qualifier.
        self.assertEqual(len(self.spurious), 7)
        for c in self.spurious:
            self.assertTrue(c[6] is None
                            or not _is_bare_name_variant(c[6]), c)


if __name__ == "__main__":
    unittest.main(verbosity=2)
