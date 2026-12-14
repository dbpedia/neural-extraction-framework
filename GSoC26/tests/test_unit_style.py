"""Offline tests for train-learned "(unit)" literal conventions (train data
only, no network, no LLM, no Redis).

learn_value_formats() used to learn a canonical unit from the parenthesized
train values alone: bare numbers for the same predicate were never counted, so
8_celestialbody orbitalPeriod (6 distinct facts "V (days)" vs 8 bare) learned
"days" and the emitter appended "(days)" to every value. The unit is now kept
only when it is at least as common as the bare form, counted over distinct
(subject, value) facts so that one fact repeated across many train sentences
does not outvote the rest.

Run from GSoC26/tests:  USE_TF=0 PYTHONPATH=../src python3 test_unit_style.py
"""
import contextlib
import io
import os
import sys

os.environ.setdefault("USE_TF", "0")

import text2kg_harness as h
from autonomous_pipeline_v13 import _normalize_literal

with contextlib.redirect_stdout(io.StringIO()):
    VF = {d: h.learn_value_formats(d) for d in
          ("8_celestialbody", "5_athlete", "16_city", "11_meanoftransportation", "3_airport")}

results = []


def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")


def emit(domain, pid, raw, rng="number"):
    return _normalize_literal(raw, pid, rng, None, VF[domain].get(pid))


print("== learned: bare-majority pids no longer learn a unit ==")
cb = VF["8_celestialbody"]
check("orbitalPeriod unit", cb.get("orbitalPeriod", {}).get("unit"), None)
check("orbitalPeriod unit_bare", cb.get("orbitalPeriod", {}).get("unit_bare"), True)
check("periapsis unit", cb.get("periapsis", {}).get("unit"), None)
check("periapsis unit_bare", cb.get("periapsis", {}).get("unit_bare"), True)
check("athlete height unit", VF["5_athlete"].get("height", {}).get("unit"), None)
check("athlete height unit_bare", VF["5_athlete"].get("height", {}).get("unit_bare"), True)

print("== learned: unit-majority pids keep their unit ==")
check("apoapsis unit", cb.get("apoapsis", {}).get("unit"), "kilometres")
check("escapeVelocity unit", cb.get("escapeVelocity", {}).get("unit"), "kilometrePerSeconds")
check("mass unit", cb.get("mass", {}).get("unit"), "kilograms")
# 13 raw "(unit)" vs 39 raw bare triples, but 8 vs 2 distinct facts: the raw
# count would wrongly drop this unit (test gold: 9/9 carry it).
check("city populationDensity unit",
      VF["16_city"].get("populationDensity", {}).get("unit"),
      "inhabitants per square kilometre")
check("meanoftransportation length unit",
      VF["11_meanoftransportation"].get("length", {}).get("unit"), "millimetres")
check("unit-majority pid has no unit_bare",
      cb.get("apoapsis", {}).get("unit_bare"), None)

print("== emission: bare-majority pids emit the bare number ==")
check('orbitalPeriod "8788850000.0"',
      emit("8_celestialbody", "orbitalPeriod", "8788850000.0"), ("8788850000.0", False))
check('orbitalPeriod "360.29 days" (inline unit stripped)',
      emit("8_celestialbody", "orbitalPeriod", "360.29 days"), ("360.29", False))
check('periapsis "88234300000.0 kilometres"',
      emit("8_celestialbody", "periapsis", "88234300000.0 kilometres"), ("88234300000.0", False))
check('athlete height "1.905m"',
      emit("5_athlete", "height", "1.905m"), ("1.905", False))
check('athlete height "1.9558 metres"',
      emit("5_athlete", "height", "1.9558 metres"), ("1.9558", False))

print("== regressions: unit-majority pids still get the canonical unit ==")
check('apoapsis "254989570.60815 kilometers"',
      emit("8_celestialbody", "apoapsis", "254989570.60815 kilometers"),
      ("254989570.60815 (kilometres)", False))
check('escapeVelocity "0.0068 km/s"',
      emit("8_celestialbody", "escapeVelocity", "0.0068 km/s"),
      ("0.0068 (kilometrePerSeconds)", False))
check('populationDensity "1299.0"',
      emit("16_city", "populationDensity", "1299.0"),
      ("1299.0 (inhabitants per square kilometre)", False))
check("explicit '(days)' value kept verbatim",
      emit("8_celestialbody", "orbitalPeriod", "360.29 (days)"), ("360.29 (days)", False))

print("== regressions: pids with no unit in train are untouched ==")
check('runwayLength "2194 feet"',
      emit("3_airport", "runwayLength", "2194 feet"), ("2194.0", False))
check("no unit keys on a never-unit pid",
      sorted(k for k in VF["3_airport"].get("runwayLength", {}) if k.startswith("unit")), [])

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
