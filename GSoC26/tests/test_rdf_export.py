"""Offline tests for rdf_export.py (no network, no LLM, no Redis).

Covers the cases in issue #82 against the committed
examples/phase0_results.json, plus unit cases with a small hand-built
ontology (so the suite stays fast — the real dbpedia.owl is only parsed
once, for the end-to-end test).

Run:  python3 tests/test_rdf_export.py        (from GSoC26/)
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import rdflib
from rdflib import URIRef

import rdf_export

HERE = Path(__file__).resolve().parent
GSoC26 = HERE.parent
XSD = "http://www.w3.org/2001/XMLSchema#"

results = []


def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        print(f"     got:  {got!r}\n     want: {want!r}")


# Small hand-built ontology mirroring the real dbpedia.owl entries the
# tests need (no 12 MB parse for the unit cases).
FAKE_ONTOLOGY = {
    "birthDate": {"is_datatype": True, "range": XSD + "date"},
    "deathDate": {"is_datatype": True, "range": XSD + "date"},
    "member": {"is_datatype": True, "range": XSD + "string"},
    "programCost": {"is_datatype": True, "range": XSD + "double"},
    "student": {"is_datatype": False, "range": "http://dbpedia.org/ontology/Person"},
    "isPartOf": {"is_datatype": False, "range": None},
    "birthPlace": {"is_datatype": False, "range": "http://dbpedia.org/ontology/Place"},
}


def quads_of(graph):
    return list(graph.quads((None, None, None, None)))


def graph_id(quad):
    """The named graph a quad sits in (Dataset quads carry it as a URIRef)."""
    return str(quad[3])


def parse_nquads(text):
    """Parse every output line with rdflib; returns the total quad count."""
    total = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        g = rdflib.Dataset()
        g.parse(data=line, format="nquads")
        total += len(list(g.quads((None, None, None, None))))
    return total


def record_for(triples, results_list=None, sentence_id=None):
    rec = {"sentence": "Test sentence.",
           "triples": triples,
           "results": results_list or []}
    if sentence_id is not None:
        rec["sentence_id"] = sentence_id
    return rec


# ---------------------------------------------------------------------------
print("== Literal typing ==")
g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "birthDate", "obj": "1867-08-04"}]),
    FAKE_ONTOLOGY)
qs = quads_of(g)
check("birthDate full date -> xsd:date",
      [str(o.datatype) for (s, p, o, gr) in qs
       if str(p).endswith("/birthDate")],
      [XSD + "date"])
check("birthDate literal value kept", 
      [str(o) for (s, p, o, gr) in qs if str(p).endswith("/birthDate")],
      ["1867-08-04"])

g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "deathDate", "obj": "1959"}]),
    FAKE_ONTOLOGY)
check("deathDate year-only -> xsd:gYear (not xsd:date)",
      [str(o.datatype) for (s, p, o, gr) in quads_of(g)
       if str(p).endswith("/deathDate")],
      [XSD + "gYear"])

g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "birthDate", "obj": "4 August 1867",
                 "status": "faithful-unverified"}],
               results_list=[{"sub": "X", "rel": "birthDate",
                              "obj": "4 August 1867",
                              "status": "APPROVED",
                              "final_triple": '<http://dbpedia.org/resource/X> '
                              '<http://dbpedia.org/ontology/birthDate> '
                              '"4 August 1867"'}]),
    FAKE_ONTOLOGY)
check("unparseable date on xsd:date range falls back to plain literal",
      [o.datatype for (s, p, o, gr) in quads_of(g)
       if str(p).endswith("/birthDate")],
      [None])

# ---------------------------------------------------------------------------
print("== Ill-typed triples are skipped and counted ==")
g, st = rdf_export.export_record(
    record_for([
        {"sub": "Winston-Salem_State_University", "rel": "type",
         "obj": '"historically black public research university"'},
        {"sub": "Winston-Salem_State_University", "rel": "student",
         "obj": '"diverse student population"'},
        {"sub": "Winston-Salem_State_University", "rel": "member",
         "obj": '"Thurgood Marshall College Fund"'},
        {"sub": "Winston-Salem_State_University", "rel": "programCost",
         "obj": '"baccalaureate programs, graduate programs"'},
    ]),
    FAKE_ONTOLOGY)
check("skipped: literal rdf:type + literal on ObjectProperty",
      st["skipped"], {"literal_on_object_property": 2})
check("emitted: member (dbo:member IS a DatatypeProperty) + programCost",
      st["emitted"], 2)
check("programCost non-double value kept as plain literal (fallback)",
      st["literals_by_datatype"].get("datatype_fallback"), 1)
check("member literal is xsd:string",
      [o.datatype for (s, p, o, gr) in quads_of(g)
       if str(p).endswith("/member")],
      [None])  # plain literal: no datatype marker

# ---------------------------------------------------------------------------
print("== IRI encoding ==")
g, st = rdf_export.export_record(
    record_for([{"sub": 'Weird "Name" Test', "rel": "birthPlace",
                 "obj": "Some Place"}]),
    FAKE_ONTOLOGY)
text = g.serialize(format="nquads")
check("raw quote/space never appears in the emitted text",
      'Weird "Name"' not in text, True)
check("encoded IRI parses back", parse_nquads(text), len(quads_of(g)))
check("subject IRI percent-encodes space and quote",
      [str(s) for (s, p, o, gr) in quads_of(g)
       if str(p).endswith("/birthPlace")],
      ["http://dbpedia.org/resource/Weird%20%22Name%22%20Test"])

# ---------------------------------------------------------------------------
print("== Provenance ==")
g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "birthDate", "obj": "1867-08-04"}],
               results_list=[{"sub": "X", "rel": "birthDate",
                              "obj": "1867-08-04", "status": "APPROVED",
                              "gate_tier": "tier1"}],
               sentence_id="s42"),
    FAKE_ONTOLOGY)
qs = quads_of(g)
fact = [q for q in qs if graph_id(q).endswith("#sentence=s42")]
prov = [q for q in qs if graph_id(q).endswith("#provenance")]
check("fact triple in its sentence graph", len(fact), 1)
check("provenance quads: type + status + sentence + label + tier",
      len(prov), 5)
check("status is verified for an APPROVED result",
      [str(o) for (s, p, o, gr) in prov
       if str(p).endswith("/verificationStatus")],
      ["verified"])
check("gate tier recorded",
      [str(o) for (s, p, o, gr) in prov if str(p).endswith("/gateTier")],
      ["tier1"])

g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "birthDate", "obj": "1867-08-04",
                 "status": "faithful-unverified"}]),
    FAKE_ONTOLOGY)
prov = [q for q in quads_of(g) if graph_id(q).endswith("#provenance")]
check("post-#79 status field used directly",
      [str(o) for (s, p, o, gr) in prov
       if str(p).endswith("/verificationStatus")],
      ["faithful-unverified"])

g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "birthDate", "obj": "1867-08-04"}]),
    FAKE_ONTOLOGY)
prov = [q for q in quads_of(g) if graph_id(q).endswith("#provenance")]
check("no status anywhere -> faithful-unverified (never over-claims)",
      [str(o) for (s, p, o, gr) in prov
       if str(p).endswith("/verificationStatus")],
      ["faithful-unverified"])

# ---------------------------------------------------------------------------
print("== End to end: examples/phase0_results.json with the real ontology ==")
owl = GSoC26 / "data" / "dbpedia.owl"
if owl.exists():
    ontology, n_props = rdf_export.load_ontology(owl)
    check("real ontology loads 3235 properties", n_props, 3235)
    check("real ontology: member is a DatatypeProperty (issue text wrong)",
          ontology["member"], {"is_datatype": True, "range": XSD + "string"})
    check("real ontology: student is an ObjectProperty",
          ontology["student"]["is_datatype"], False)
    records = list(rdf_export.iter_records(
        GSoC26 / "examples" / "phase0_results.json"))
    check("phase0 file has 3 records", len(records), 3)
    total_in = total_out = total_skipped = 0
    all_text = []
    for i, rec in enumerate(records, 1):
        g, st = rdf_export.export_record(rec, ontology, sentence_no=i)
        total_in += st["triples_in"]
        total_out += st["emitted"]
        for reason, n in st["skipped"].items():
            total_skipped += n
        all_text.append(g.serialize(format="nquads"))
    check("phase0: 19 kept triples in", total_in, 19)
    check("phase0: 17 emitted", total_out, 17)
    check("phase0: 2 skipped (type-literal + student-literal)",
          total_skipped, 2)
    joined = "".join(all_text)
    check("every phase0 output line parses as N-Quads",
          parse_nquads(joined), total_out + 17 * 4)
    # final_triple disagrees with normalised triples for birthDate:
    # the export must use the normalised "1867-08-04", not "4 August 1867".
    check("final_triple display string is ignored (normalised value used)",
          '"4 August 1867"' not in joined and "1867-08-04" in joined, True)
    check("no quotes inside any emitted IRI",
          '<"Thurgood' not in joined and '<"' not in joined.replace('""', ''),
          True)
else:
    print("SKIP real-ontology end-to-end test (dbpedia.owl missing)")

# ---------------------------------------------------------------------------
print("== CLI ==")
with tempfile.TemporaryDirectory() as tmp:
    out_path = os.path.join(tmp, "out.nq")
    proc = subprocess.run(
        [sys.executable, str(GSoC26 / "src" / "rdf_export.py"),
         str(GSoC26 / "examples" / "phase0_results.json"),
         "-o", out_path],
        capture_output=True, text=True, cwd=str(GSoC26))
    check("CLI exits 0", proc.returncode, 0)
    summary = json.loads(proc.stderr[proc.stderr.index("{"):])
    check("CLI summary: 3 records / 17 emitted",
          (summary["records"], summary["emitted"]), (3, 17))
    text = Path(out_path).read_text(encoding="utf-8")
    check("CLI output parses as N-Quads", parse_nquads(text), 17 + 17 * 4)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
