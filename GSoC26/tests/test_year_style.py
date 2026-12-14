"""Offline tests for the learned *Year value style (train data only, no network,
no LLM). Validates against the REAL learned conventions.

v14 padded every bare year under a *Year predicate to "YYYY-01-01". Gold only
does that for some 19_film predicates; everywhere else it is a bare "1987"
(xsd:gYear). The padding is now learned per predicate from the train split.

Run:  USE_TF=0 python3 test_year_style.py
"""
import os, sys
os.environ.setdefault("USE_TF", "0")

import text2kg_harness as h
from autonomous_pipeline_v13 import (_apply_year_style, _normalize_literal,
                                     _route_unresolved_value)

results = []
def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")

vf = {d: h.learn_value_formats(d)
      for d in ("5_athlete", "14_writtenwork", "17_artist", "18_scientist", "19_film")}
qh = {d: h.learn_quote_conventions(d) for d in vf}

def style(d, pid):
    return vf[d].get(pid, {}).get("year_style")

print("== learned year styles (train split) ==")
check("5_athlete birthYear", style("5_athlete", "birthYear"), "bare")
check("14_writtenwork firstPublicationYear", style("14_writtenwork", "firstPublicationYear"), "bare")
check("17_artist activeYearsStartYear", style("17_artist", "activeYearsStartYear"), "bare")
check("19_film activeYearsStartYear", style("19_film", "activeYearsStartYear"), "padded")
check("19_film foundingYear", style("19_film", "foundingYear"), "padded")
check("19_film birthYear", style("19_film", "birthYear"), "bare")
check("18_scientist foundingYear (no train example)", style("18_scientist", "foundingYear"), None)

def route(d, pid, raw):
    return _route_unresolved_value(raw, pid, qh[d], vf[d])

print("== emission: unresolved-object path ==")
check("5_athlete birthYear 1989", route("5_athlete", "birthYear", "1989"), "1989")
check("14_writtenwork firstPublicationYear 1987",
      route("14_writtenwork", "firstPublicationYear", "1987"), "1987")
check("17_artist activeYearsStartYear 1983",
      route("17_artist", "activeYearsStartYear", "1983"), "1983")
check("19_film birthYear 1974", route("19_film", "birthYear", "1974"), "1974")
check("19_film activeYearsStartYear 1997 keeps padding",
      route("19_film", "activeYearsStartYear", "1997"), "1997-01-01")

def literal(d, pid, raw):
    # same two steps as the datatype-literal branch of extract_all_triples
    v = _apply_year_style(raw, pid, vf[d])
    return _normalize_literal(v, pid, "", qh[d].get(pid), vf[d].get(pid))

print("== emission: datatype-literal path ==")
check("18_scientist dissolutionYear 1707", literal("18_scientist", "dissolutionYear", "1707"),
      ("1707", False))
check("18_scientist foundingYear 1707", literal("18_scientist", "foundingYear", "1707"),
      ("1707", False))
check("19_film foundingYear 1926 keeps padding", literal("19_film", "foundingYear", "1926"),
      ("1926-01-01", False))

print("== no learned conventions (deploy / serve.py passes none) ==")
check("birthYear 1987, value_formats=None", _route_unresolved_value("1987", "birthYear", None, None),
      "1987")

print("== regressions must not move ==")
check("non-*Year pid untouched", _apply_year_style("1987", "foundingDate", {"foundingDate": {"year_style": "padded"}}),
      "1987")
check("non-year value untouched", _apply_year_style("ELA-3", "foundingYear", {"foundingYear": {"year_style": "padded"}}),
      "ELA-3")
check("3-digit year still zero-padded, not date-padded",
      _normalize_literal(_apply_year_style("927", "foundingYear", vf["19_film"]), "foundingYear"),
      ("0927", False))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
