"""Offline tests for rdf_export.py (no network, no LLM, no Redis).

Covers the cases in issue #82 against the committed
examples/phase0_results.json, plus unit cases with a small hand-built
ontology (so the suite stays fast — the real dbpedia.owl is only parsed
once, for the end-to-end test).

Run:  python3 tests/test_rdf_export.py        (from GSoC26/)
"""
import json
import os
import shutil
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
    "eventDate": {"is_datatype": True, "range": XSD + "dateTime"},
    "member": {"is_datatype": True, "range": XSD + "string"},
    "programCost": {"is_datatype": True, "range": XSD + "double"},
    "price": {"is_datatype": True, "range": XSD + "decimal"},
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

# --- CodeRabbit review of PR #88: calendar bounds, not just shape ---
def _date_case(obj, rel="birthDate"):
    gg, ss = rdf_export.export_record(
        record_for([{"sub": "X", "rel": rel, "obj": obj}]), FAKE_ONTOLOGY)
    lits = [(str(o.datatype) if o.datatype is not None else None, str(o))
            for (s, p, o, gr) in quads_of(gg)
            if str(p).endswith("/" + rel)]
    return lits[0][0] if lits else None, ss["literals_by_datatype"].get(
        "datatype_fallback", 0)

check("month 13 is not a gYearMonth (falls back, counted)",
      _date_case("2026-13"), (None, 1))
check("Feb 30 is not a date (falls back, counted)",
      _date_case("2026-02-30"), (None, 1))
check("valid year-month still typed gYearMonth",
      _date_case("2026-02", rel="deathDate"), (XSD + "gYearMonth", 0))
check("valid dateTime typed",
      _date_case("2026-01-15T10:30:00Z", rel="eventDate"),
      (XSD + "dateTime", 0))
check("hour 25 is not a dateTime (falls back, counted)",
      _date_case("2026-01-15T25:00:00Z", rel="eventDate"), (None, 1))
check("Feb 30 is not a dateTime (falls back, counted)",
      _date_case("2026-02-30T10:00:00", rel="eventDate"), (None, 1))
# End-of-day 24:00:00 is valid xsd:dateTime (XSD 3.2.7.1); it is
# emitted as the equivalent next-day 00:00:00, not a string fallback.
def _datetime_value(obj):
    gg, ss = rdf_export.export_record(
        record_for([{"sub": "X", "rel": "eventDate", "obj": obj}]),
        FAKE_ONTOLOGY)
    lits = [(str(o), str(o.datatype) if o.datatype is not None else None)
            for (s, p, o, gr) in quads_of(gg)
            if str(p).endswith("/eventDate")]
    return lits[0] if lits else (None, None)

check("end-of-day 24:00:00Z normalised to next-day midnight",
      _datetime_value("2026-01-15T24:00:00Z"),
      # rdflib renders the Z offset as +00:00 in str(Literal).
      ("2026-01-16T00:00:00+00:00", XSD + "dateTime"))
check("end-of-day across a year boundary, offset kept",
      _datetime_value("2026-12-31T24:00:00+05:30"),
      ("2027-01-01T00:00:00+05:30", XSD + "dateTime"))
check("24:00:01 is not end-of-day (falls back, counted)",
      _date_case("2026-01-15T24:00:01Z", rel="eventDate"), (None, 1))
check("Feb 30 at 24:00:00 is still impossible (falls back, counted)",
      _date_case("2026-02-30T24:00:00Z", rel="eventDate"), (None, 1))
check("offset minutes 99 at 24:00:00 invalid (falls back, counted)",
      _date_case("2020-01-31T24:00:00+10:99", rel="eventDate"), (None, 1))
check("offset minutes 99 in a normal dateTime invalid (falls back)",
      _date_case("2020-01-31T10:00:00+10:99", rel="eventDate"), (None, 1))
check("offset beyond +14:00 invalid (falls back, counted)",
      _date_case("2020-01-31T10:00:00+15:00", rel="eventDate"), (None, 1))
check("9999-12-31T24:00:00Z overflows next day (falls back, counted)",
      _date_case("9999-12-31T24:00:00Z", rel="eventDate"), (None, 1))
check("9999-12-30T24:00:00Z still normalises",
      _datetime_value("9999-12-30T24:00:00Z"),
      ("9999-12-31T00:00:00+00:00", XSD + "dateTime"))
# Shape inference (no range): the same month check applies.
g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "unknownPred", "obj": '"2026-13"'}]),
    FAKE_ONTOLOGY)
check("shape inference: month 13 is a plain string, not gYearMonth",
      [o.datatype for (s, p, o, gr) in quads_of(g)
       if str(p).endswith("/unknownPred")],
      [None])

# --- CodeRabbit review of PR #88: scientific notation ---
def _num_case(obj, rel="programCost"):
    gg, ss = rdf_export.export_record(
        record_for([{"sub": "X", "rel": rel, "obj": obj}]), FAKE_ONTOLOGY)
    lits = [(str(o.datatype) if o.datatype is not None else None, str(o))
            for (s, p, o, gr) in quads_of(gg)
            if str(p).endswith("/" + rel)]
    return lits[0][0] if lits else None, ss["literals_by_datatype"].get(
        "datatype_fallback", 0)

check("double range accepts 1e6 (no fallback)",
      _num_case("1e6"), (XSD + "double", 0))
check("double range accepts 1.5e-3 (no fallback)",
      _num_case("1.5e-3"), (XSD + "double", 0))
check("decimal range rejects 1e6 (falls back, counted)",
      _num_case("1e6", rel="price"), (None, 1))
check("decimal range still accepts plain decimals",
      _num_case("12.50", rel="price"), (XSD + "decimal", 0))
g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "unknownPred", "obj": '"1e6"'}]),
    FAKE_ONTOLOGY)
check("shape inference: 1e6 typed xsd:double",
      [str(o.datatype) for (s, p, o, gr) in quads_of(g)
       if str(p).endswith("/unknownPred")],
      [XSD + "double"])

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

# --- CodeRabbit review of PR #88: sentence_id 0, IRI encoding ---
g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "birthPlace", "obj": "Some Place"}],
               sentence_id=0),
    FAKE_ONTOLOGY, sentence_no=7)
check("sentence_id 0 is kept, not replaced by the position",
      sorted({graph_id(q) for q in quads_of(g)}),
      ["urn:nef:extraction#provenance",
       "urn:nef:extraction#sentence=0"])
g, st = rdf_export.export_record(
    record_for([{"sub": "X", "rel": "birthPlace", "obj": "Some Place"}],
               sentence_id="chapter 1"),
    FAKE_ONTOLOGY)
text = g.serialize(format="nquads")
check("sentence ID with a space is percent-encoded in the graph IRI",
      "#sentence=chapter%201" in text, True)
check("encoded sentence graph parses back",
      parse_nquads(text), len(quads_of(g)))
# A literal % in a sentence ID must not collide with an encoded form:
# "a/b" -> a%2Fb and "a%2Fb" -> a%252Fb are different graphs.
_graphs = []
for _sid in ("a/b", "a%2Fb"):
    _g, _st = rdf_export.export_record(
        record_for([{"sub": "X", "rel": "birthPlace", "obj": "Some Place"}],
                   sentence_id=_sid),
        FAKE_ONTOLOGY)
    _graphs.append(sorted({graph_id(q) for q in quads_of(_g)
                           if "#sentence=" in graph_id(q)}))
check("sentence IDs a/b and a%2Fb do not share a graph",
      _graphs,
      [["urn:nef:extraction#sentence=a%2Fb"],
       ["urn:nef:extraction#sentence=a%252Fb"]])

# --- CodeRabbit review of PR #88: ambiguous marker must not KeyError ---
# dbo:foo is an ObjectProperty AND two class-scoped DatatypeProperties
# share its local name: the first conflict marks it ambiguous, and the
# second must not read prev["is_datatype"] off the marker.
with tempfile.TemporaryDirectory() as tmp:
    owl_path = os.path.join(tmp, "mini.owl")
    Path(owl_path).write_text(
        '<?xml version="1.0"?>\n'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"\n'
        '         xmlns:owl="http://www.w3.org/2002/07/owl#">\n'
        '  <owl:ObjectProperty rdf:about="http://dbpedia.org/ontology/foo"/>\n'
        '  <owl:DatatypeProperty rdf:about="http://dbpedia.org/ontology/A/foo"/>\n'
        '  <owl:DatatypeProperty rdf:about="http://dbpedia.org/ontology/B/foo"/>\n'
        '  <owl:ObjectProperty rdf:about="http://dbpedia.org/ontology/bar"/>\n'
        '  <owl:DatatypeProperty rdf:about="http://dbpedia.org/ontology/bar"/>\n'
        '</rdf:RDF>\n', encoding="utf-8")
    props, _n = rdf_export.load_ontology(owl_path)
check("third conflicting declaration does not raise; both names dropped",
      ("foo" in props, "bar" in props), (False, False))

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

# --- CodeRabbit review of PR #88: provenance node is per occurrence ---
# The same fact in two sentences must get two provenance nodes, each
# carrying its own sentence + status — otherwise a verified and an
# unverified occurrence would be indistinguishable.
same_triple = {"sub": "X", "rel": "birthDate", "obj": "1867-08-04"}
g1, _ = rdf_export.export_record(
    record_for([dict(same_triple, status="verified")], sentence_id="s1"),
    FAKE_ONTOLOGY)
g2, _ = rdf_export.export_record(
    record_for([dict(same_triple, status="faithful-unverified")],
               sentence_id="s2"),
    FAKE_ONTOLOGY)
prov_by_node = {}
for g in (g1, g2):
    for q in quads_of(g):
        if graph_id(q).endswith("#provenance"):
            s, p, o, gr = q
            prov_by_node.setdefault(str(s), {})[str(p).split("/")[-1]] = str(o)
check("same fact in two sentences -> two distinct provenance nodes",
      len(prov_by_node), 2)
check("each node's status matches its own sentence",
      sorted((v.get("sourceSentence", "").rsplit("=", 1)[-1],
              v.get("verificationStatus"))
             for v in prov_by_node.values()),
      [("s1", "verified"), ("s2", "faithful-unverified")])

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
    # --- CodeRabbit review of PR #88: -o must never truncate the input ---
    in_path = os.path.join(tmp, "in.jsonl")
    shutil.copyfile(str(GSoC26 / "examples" / "phase0_results.json"), in_path)
    before = Path(in_path).read_bytes()
    proc = subprocess.run(
        [sys.executable, str(GSoC26 / "src" / "rdf_export.py"),
         in_path, "-o", in_path],
        capture_output=True, text=True, cwd=str(GSoC26))
    check("CLI -o <input> exits 2 and leaves the input untouched",
          (proc.returncode, Path(in_path).read_bytes() == before), (2, True))
    link_path = os.path.join(tmp, "link.jsonl")
    try:
        os.symlink(in_path, link_path)
    except OSError:
        # Windows without Developer Mode / elevation cannot create
        # symlinks (WinError 1314) -- skip only this sub-test there.
        print("  skip CLI -o <symlink-to-input>: symlinks unsupported here")
    else:
        proc = subprocess.run(
            [sys.executable, str(GSoC26 / "src" / "rdf_export.py"),
             in_path, "-o", link_path],
            capture_output=True, text=True, cwd=str(GSoC26))
        check("CLI -o <symlink-to-input> exits 2 and leaves input untouched",
              (proc.returncode, Path(in_path).read_bytes() == before),
              (2, True))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
