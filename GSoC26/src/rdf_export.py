"""Offline RDF (N-Quads) export for NEF 2.0 pipeline output. Fixes #82.

Turns pipeline output (``extract_all_triples`` JSON, or the committed
``examples/phase0_results.json`` shape) into valid RDF for the Databus
release planned in ``SCALING_PROPOSAL.md`` §6 — without needing an LLM,
Redis, or the surface-form index.

Design answers to the open questions in #82 (all provisional, easy to
change if the maintainers prefer otherwise):

1. Provenance format: N-Quads, one named graph per sentence
   (``<base>#sentence=N``). The fact triple lives in its sentence graph;
   per-triple provenance (verification status, gate tier) lives in a
   single ``<base>#provenance`` graph as triples about a deterministic
   node (``urn:nef:triple:<sha1>``) — one node per (sentence graph,
   triple) occurrence, so the same fact in two sentences gets two
   nodes with their own statuses. RDF-star was not used: N-Quads
   keeps the fact graphs clean for Databus consumers.
2. Sentence ID: ``<base>#sentence=N`` where N is the record's
   ``sentence_id``/``id`` when present, else its 1-based position in the
   input. ``--graph-base`` sets the base; a record's ``source`` URI (a
   Wikipedia page IRI) overrides it for that record's sentence graph.
3. Ill-typed triples: a literal object on an ``owl:ObjectProperty``
   (or on ``rdf:type``) is SKIPPED and counted in the summary — it is
   not valid RDF for that predicate. A literal whose *value* does not
   fit its datatype range (e.g. ``programCost "baccalaureate programs…"``
   on an ``xsd:double`` range) is kept as a plain ``xsd:string`` literal
   and counted as a ``datatype_fallback`` instead of being dropped.

Data rules (all verified against ``examples/phase0_results.json``):

- The exporter reads the NORMALISED ``triples`` list (``sub``/``rel``/
  ``obj``), never the ``final_triple`` display string — the two disagree
  (e.g. ``"4 August 1867"`` vs ``1867-08-04``) and ``final_triple`` can
  put quotes inside an IRI.
- Literal vs resource is decided from the ONTOLOGY (``dbpedia.owl``):
  ``owl:DatatypeProperty`` → literal, ``owl:ObjectProperty`` →
  resource. That is why ``deathDate "1959"`` (unquoted in the triples
  list) is still a literal, and why ``member "Thurgood Marshall
  College Fund"`` is EMITTED, not skipped: ``dbo:member`` is declared
  a DatatypeProperty with ``xsd:string`` range, so the issue text's
  assumption that it needs a resource is wrong per the ontology.
- Literals are typed from the predicate's ``rdfs:range``:
  ``xsd:date`` / ``xsd:gYear`` / ``xsd:gYearMonth`` / ``xsd:integer`` /
  ``xsd:decimal`` / ``xsd:double`` / ``xsd:string``. A year-only value
  on an ``xsd:date`` range (``deathDate "1959"``) becomes ``xsd:gYear``.
- Verification status comes from the triple's own ``status`` field
  when present (the shape PR #87 adds: ``verified`` /
  ``faithful-unverified``); otherwise it is derived from the matching
  ``results`` entry (``APPROVED``/``OVERRIDE`` → ``verified``), and
  defaults to ``faithful-unverified`` when nothing is known — the
  exporter never claims a triple verified without evidence.

Usage (from GSoC26/):

    python3 src/rdf_export.py examples/phase0_results.json > out.nq
    python3 src/rdf_export.py pipeline_output.jsonl -o out.nq
    python3 src/rdf_export.py in.jsonl --no-ontology   # shape-based typing only

Input is JSONL (one record per line) or a single JSON document (a list
of records, or one record). A record is a pipeline-output dict, or
``{"output": <pipeline-output>}``, or the phase-0 shape
``{"output": {"triples": <pipeline-output>}}``. N-Quads go to stdout
(or ``-o``); a JSON summary (counts, skips by reason) goes to stderr.
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import rdflib
from rdflib import RDF, RDFS, OWL, XSD, Literal, Namespace, URIRef

DBO = Namespace("http://dbpedia.org/ontology/")
DBR = Namespace("http://dbpedia.org/resource/")
# Provisional vocabulary for the provenance triples (see module docstring).
NEF = Namespace("http://dbpedia.org/nef/")

DEFAULT_GRAPH_BASE = "urn:nef:extraction"
DEFAULT_ONTOLOGY = Path(__file__).resolve().parent.parent / "data" / "dbpedia.owl"

VERIFIED_STATUSES = {"verified"}
GATE_VERIFIED = {"APPROVED", "OVERRIDE"}

# Characters N-Triples forbids inside <...>. Percent-encode them (and
# controls); everything else — including non-ASCII, which N-Triples
# allows as UTF-8 — is left as-is.
_NT_FORBIDDEN = set(' "<>{}|^`\\')
_STRUCTURAL = set("/?#[]%")


def _encode_iri_part(text, structural=False):
    """Percent-encode characters illegal in an N-Triples IRI.

    ``structural=True`` also encodes ``/?#[]%`` (for local names and
    sentence IDs, where those would change the URI structure or, for
    ``%``, collide with an already-encoded form — IDs ``a/b`` and
    ``a%2Fb`` must not share a graph); full URIs keep them.
    """
    out = []
    for ch in text:
        if (ch in _NT_FORBIDDEN or ord(ch) < 0x20
                or (structural and ch in _STRUCTURAL)):
            out.append("%{:02X}".format(ord(ch)))
        else:
            out.append(ch)
    return "".join(out)


def _strip_quotes(value):
    value = value.strip()
    if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    return value


# ---------------------------------------------------------------------------
# Ontology
# ---------------------------------------------------------------------------

def load_ontology(path):
    """Map dbo predicate local-name -> {"is_datatype": bool, "range": str|None}.

    Only properties in the DBpedia ontology namespace are indexed, mirroring
    ``load_full_dbpedia_ontology`` in autonomous_pipeline_v13.py. Returns
    (props, n_unique_uris); ({}, 0) with a warning when the file cannot be
    read — the exporter then falls back to shape-based typing (see
    ``literal_for``). Class-scoped sub-property declarations
    (``dbo:Stream/dischargeAverage``) share their top-level property's
    local name and are merged onto it.
    """
    graph = rdflib.Graph()
    try:
        graph.parse(str(path), format="xml")
    except Exception as exc:  # missing file, bad XML — degrade, don't die
        print(f"rdf_export: warning: cannot load ontology {path} ({exc}); "
              "range checks disabled", file=sys.stderr)
        return {}, 0
    props = {}
    for prop_type, is_datatype in ((OWL.ObjectProperty, False),
                                   (OWL.DatatypeProperty, True)):
        for prop in graph.subjects(RDF.type, prop_type):
            uri = str(prop)
            if "dbpedia.org/ontology" not in uri:
                continue
            name = uri.rsplit("/", 1)[-1]
            range_val = graph.value(prop, RDFS.range)
            entry = {
                "is_datatype": is_datatype,
                "range": str(range_val) if range_val else None,
                "uri": uri,
            }
            prev = props.get(name)
            if prev is None:
                props[name] = entry
                continue
            # A name already marked ambiguous stays ambiguous: a third
            # declaration must not read prev["is_datatype"] / prev["uri"]
            # off the {"ambiguous": True} marker (KeyError) — skip any
            # further merging for that name.
            if prev.get("ambiguous"):
                continue
            # Same local name on several URIs: class-scoped sub-properties
            # (dbo:Stream/dischargeAverage) of one top-level property.
            # Prefer the top-level declaration; if the declarations ever
            # disagree on datatype-ness, the name is ambiguous — drop it
            # so convert_triple falls back to the quoting heuristic.
            if prev["is_datatype"] != entry["is_datatype"]:
                props[name] = {"ambiguous": True}
            elif prev["uri"] != "http://dbpedia.org/ontology/" + name:
                props[name] = entry
    ambiguous = [n for n, e in props.items() if e.get("ambiguous")]
    for name in ambiguous:
        del props[name]
    if ambiguous:
        print(f"rdf_export: warning: {len(ambiguous)} ambiguous predicate "
              f"names dropped: {sorted(ambiguous)[:10]}", file=sys.stderr)
    for entry in props.values():
        entry.pop("uri", None)
    return props, len(set(
        str(p) for t in (OWL.ObjectProperty, OWL.DatatypeProperty)
        for p in graph.subjects(RDF.type, t)
        if "dbpedia.org/ontology" in str(p)))


# ---------------------------------------------------------------------------
# Literal typing
# ---------------------------------------------------------------------------

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_GYEARMONTH_RE = re.compile(r"^\d{4}-\d{2}$")
_GYEAR_RE = re.compile(r"^\d{4}$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_DECIMAL_RE = re.compile(r"^[+-]?\d+\.\d+$")
# Float/double lexical form, including scientific notation ("1e6",
# "1.5e-3", ".5e2"). NOT valid for xsd:decimal, which has no exponent.
_FLOAT_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?"
                          r"(\.\d+)?(Z|[+-]\d{2}:\d{2})?$")


def _is_valid_date(value):
    try:
        datetime.date(*map(int, value.split("-")))
        return True
    except ValueError:
        return False


def _is_valid_year_month(value):
    """"YYYY-MM" with a real month (01-12); the regex alone accepts 13-99."""
    try:
        _year, month = map(int, value.split("-"))
        return 1 <= month <= 12
    except ValueError:
        return False


def _is_valid_datetime(value):
    """Full calendar + clock check for an xsd:dateTime lexical form.

    The shape regex accepts e.g. "2026-02-30T25:00:00" — fromisoformat
    rejects the impossible day/hour (and a bad month, minute, second,
    or UTC offset), so invalid values fall back to a plain string.
    The one form fromisoformat rejects but XSD permits is end-of-day
    "24:00:00" (midnight at the end of the named day); that is valid
    here and normalised by _normalise_end_of_day before emission.
    """
    if _normalise_end_of_day(value) is not None:
        return True
    # fromisoformat accepts offset minutes >= 60 ("+10:99" -> +11:39)
    # and offsets beyond the XSD timezone range (-14:00..+14:00).
    tz = _TZ_RE.search(value)
    if tz and not _is_valid_tz_offset(tz.group(0)):
        return False
    try:
        datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


_TZ_RE = re.compile(r"[+-]\d{2}:\d{2}$")


def _is_valid_tz_offset(tz):
    """XSD timezone offset: minutes 00-59, total within -14:00..+14:00."""
    hours, minutes = int(tz[1:3]), int(tz[4:6])
    return minutes <= 59 and hours * 60 + minutes <= 14 * 60


_END_OF_DAY_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ]24:00(:00(\.0+)?)?"
    r"(Z|[+-]\d{2}:\d{2})?$")


def _normalise_end_of_day(value):
    """``2026-01-15T24:00:00Z`` -> ``2026-01-16T00:00:00Z``, else None.

    XML Schema permits hour 24 only with zero minutes/seconds; it
    denotes midnight at the end of the named day. Emitting the
    equivalent next-day form keeps the instant, stays valid
    xsd:dateTime, and parses in consumers (rdflib included) that
    reject hour 24. An impossible date (2026-02-30T24:00:00) is not
    normalised — it stays invalid and falls back to a string.
    """
    m = _END_OF_DAY_RE.match(value)
    if not m:
        return None
    try:
        day = datetime.date(int(m.group(1)), int(m.group(2)),
                            int(m.group(3)))
    except ValueError:
        return None
    tz = m.group(6) or ""
    if tz and tz != "Z" and not _is_valid_tz_offset(tz):
        return None
    try:
        next_day = day + datetime.timedelta(days=1)
    except OverflowError:
        # 9999-12-31T24:00:00 has no representable next day; the
        # caller falls back to a counted plain string.
        return None
    return "{}T00:00:00{}".format(next_day, tz)


def _typed_literal(value, range_iri):
    """Return (rdflib Literal, datatype label, fell_back: bool).

    ``range_iri`` is the predicate's ``rdfs:range`` (an XSD datatype IRI),
    or None when unknown — then the datatype is inferred from the value's
    shape alone. A value that does not fit its declared range falls back
    to a plain string literal instead of emitting an invalid lexical form.
    """
    xsd = "http://www.w3.org/2001/XMLSchema#"
    if range_iri == xsd + "date":
        if _DATE_RE.match(value) and _is_valid_date(value):
            return Literal(value, datatype=XSD.date), "xsd:date", False
        if _GYEARMONTH_RE.match(value) and _is_valid_year_month(value):
            return Literal(value, datatype=XSD.gYearMonth), "xsd:gYearMonth", False
        if _GYEAR_RE.match(value):
            return Literal(value, datatype=XSD.gYear), "xsd:gYear", False
    elif range_iri == xsd + "gYearMonth":
        if _GYEARMONTH_RE.match(value) and _is_valid_year_month(value):
            return Literal(value, datatype=XSD.gYearMonth), "xsd:gYearMonth", False
    elif range_iri == xsd + "gYear":
        if _GYEAR_RE.match(value):
            return Literal(value, datatype=XSD.gYear), "xsd:gYear", False
    elif range_iri == xsd + "dateTime":
        if _DATETIME_RE.match(value) and _is_valid_datetime(value):
            # End-of-day 24:00:00 is emitted as next-day 00:00:00.
            value = _normalise_end_of_day(value) or value
            return Literal(value, datatype=XSD.dateTime), "xsd:dateTime", False
    elif range_iri in (xsd + "integer", xsd + "long", xsd + "int",
                       xsd + "short", xsd + "byte",
                       xsd + "nonNegativeInteger", xsd + "positiveInteger"):
        if _INT_RE.match(value):
            return Literal(value, datatype=XSD.integer), "xsd:integer", False
    elif range_iri in (xsd + "decimal", xsd + "double", xsd + "float"):
        if range_iri == xsd + "decimal":
            # xsd:decimal has no exponent form: "1e6" is NOT a valid
            # decimal lexical form, so it falls back to a plain string.
            if _DECIMAL_RE.match(value) or _INT_RE.match(value):
                return Literal(value, datatype=XSD.decimal), "xsd:decimal", False
        elif _FLOAT_RE.match(value):
            # float/double accept scientific notation ("1e6", "1.5e-3").
            return Literal(value, datatype=XSD.double), "xsd:double", False
    elif range_iri == xsd + "boolean":
        if value in ("true", "false", "1", "0"):
            return Literal(value, datatype=XSD.boolean), "xsd:boolean", False
    elif range_iri == xsd + "string":
        return Literal(value), "xsd:string", False
    elif range_iri is None:
        # No range info: type by shape alone.
        if _DATE_RE.match(value) and _is_valid_date(value):
            return Literal(value, datatype=XSD.date), "xsd:date", False
        if _GYEARMONTH_RE.match(value) and _is_valid_year_month(value):
            return Literal(value, datatype=XSD.gYearMonth), "xsd:gYearMonth", False
        if _GYEAR_RE.match(value):
            return Literal(value, datatype=XSD.gYear), "xsd:gYear", False
        if _INT_RE.match(value):
            return Literal(value, datatype=XSD.integer), "xsd:integer", False
        if _DECIMAL_RE.match(value):
            return Literal(value, datatype=XSD.decimal), "xsd:decimal", False
        if _FLOAT_RE.match(value):
            return Literal(value, datatype=XSD.double), "xsd:double", False
        return Literal(value), "xsd:string", False
    # Range is a class IRI (or an unhandled datatype) on a datatype
    # property: contradictory metadata — keep the value as a plain literal.
    return Literal(value), "xsd:string", True


# ---------------------------------------------------------------------------
# Triple conversion
# ---------------------------------------------------------------------------

def predicate_iri(rel):
    """``birthPlace`` -> dbo:birthPlace; ``type`` -> rdf:type."""
    return RDF.type if rel == "type" else DBO[rel]


def resource_iri(local_name):
    """``Borzyszkowy`` -> dbr:Borzyszkowy, encoding IRI-illegal characters."""
    name = _strip_quotes(local_name)
    if name.startswith(("http://", "https://")):
        return URIRef(_encode_iri_part(name))
    return DBR[_encode_iri_part(name, structural=True)]


def _is_quoted(value):
    value = value.strip()
    return len(value) >= 2 and value.startswith('"') and value.endswith('"')


def triple_status(triple, results_by_key):
    """(status, gate_tier) for one kept triple.

    Prefers the triple's own ``status`` field (the shape PR #87 adds);
    otherwise derives it from the matching ``results`` entry
    (APPROVED/OVERRIDE -> verified); otherwise ``faithful-unverified``.
    """
    status = triple.get("status")
    if status in VERIFIED_STATUSES or status == "faithful-unverified":
        return status, triple.get("gate_tier")
    key = (triple.get("sub", ""), triple.get("rel", ""),
           triple.get("obj", ""))
    entry = results_by_key.get(key) or {}
    gate_tier = entry.get("gate_tier") or triple.get("gate_tier")
    if (entry.get("status") or "") in GATE_VERIFIED:
        return "verified", gate_tier
    return "faithful-unverified", gate_tier


def convert_triple(triple, ontology):
    """Convert one kept ``{"sub","rel","obj"}`` triple to RDF terms.

    Returns (subject, predicate, object, datatype_label, fell_back) or
    (None, reason) when the triple is ill-typed and must be skipped.
    """
    sub = (triple.get("sub") or "").strip()
    rel = (triple.get("rel") or "").strip()
    obj = (triple.get("obj") or "").strip()
    if not sub or not rel or not obj:
        return None, "empty_field"
    pred = predicate_iri(rel)
    info = ontology.get(rel) if rel != "type" else None
    if rel == "type":
        # rdf:type needs a class IRI as object — a literal is ill-typed.
        if _is_quoted(obj):
            return None, "literal_on_object_property"
        return resource_iri(sub), pred, DBO[_encode_iri_part(
            _strip_quotes(obj), structural=True)], "resource", False
    if info is not None:
        if info["is_datatype"]:
            literal, label, fell_back = _typed_literal(_strip_quotes(obj),
                                                       info["range"])
            return resource_iri(sub), pred, literal, label, fell_back
        # ObjectProperty with a literal object is ill-typed: skip it.
        if _is_quoted(obj):
            return None, "literal_on_object_property"
        return resource_iri(sub), pred, resource_iri(obj), "resource", False
    # Predicate unknown to the ontology: decide by quoting.
    if _is_quoted(obj):
        literal, label, fell_back = _typed_literal(_strip_quotes(obj), None)
        return resource_iri(sub), pred, literal, label, fell_back
    return resource_iri(sub), pred, resource_iri(obj), "resource", False


# ---------------------------------------------------------------------------
# Record export
# ---------------------------------------------------------------------------

def _pipeline_output(record):
    """Unwrap a record to (pipeline-output dict, source URI|None, id|None)."""
    source = None
    sid = None
    if isinstance(record, dict):
        raw_source = record.get("source") or record.get("page")
        if isinstance(raw_source, str) and raw_source.startswith(
                ("http://", "https://")):
            source = raw_source
        sid = record.get("sentence_id")
        if sid is None:
            # NB: 0 is a valid sentence ID — do not use `or` here, it
            # would discard it and fall back to the positional number.
            sid = record.get("id")
        out = record.get("output", record)
        if isinstance(out, dict) and isinstance(out.get("triples"), dict):
            return out["triples"], source, sid
        if isinstance(out, dict):
            return out, source, sid
    return {}, source, sid


def export_record(record, ontology, graph_base=DEFAULT_GRAPH_BASE,
                  sentence_no=1):
    """Export one pipeline-output record to N-Quads (rdflib graph + stats).

    Returns (ConjunctiveGraph, stats) where stats counts triples seen,
    emitted, skipped (by reason), literals by datatype and provenance quads.
    """
    pipe, source, sid = _pipeline_output(record)
    base = source or graph_base
    # Percent-encode the sentence ID before interpolation: an ID with a
    # space (e.g. "chapter 1") would otherwise produce an IRI that
    # N-Quads serialization rejects, aborting the whole export.
    # Ordinary IDs (alphanumerics, "-", "_") pass through unchanged.
    sid_text = str(sid if sid is not None else sentence_no)
    graph_iri = URIRef(f"{base}#sentence={_encode_iri_part(sid_text, structural=True)}")
    prov_graph = URIRef(f"{graph_base}#provenance")
    graph = rdflib.Dataset()

    kept = pipe.get("triples") or []
    if not kept and pipe.get("results"):
        kept = [{"sub": r.get("sub", ""), "rel": r.get("rel", ""),
                 "obj": r.get("obj", ""), "status": r.get("status", ""),
                 "gate_tier": r.get("gate_tier")}
                for r in pipe["results"] if r.get("kept")]
    results_by_key = {}
    for r in pipe.get("results") or []:
        results_by_key[(r.get("sub", ""), r.get("rel", ""),
                        r.get("obj", ""))] = r

    stats = {"triples_in": 0, "emitted": 0, "skipped": {},
             "skipped_examples": [], "literals_by_datatype": {},
             "provenance_quads": 0}
    for triple in kept:
        stats["triples_in"] += 1
        converted = convert_triple(triple, ontology)
        if converted[0] is None:
            reason = converted[1]
            stats["skipped"][reason] = stats["skipped"].get(reason, 0) + 1
            if len(stats["skipped_examples"]) < 10:
                stats["skipped_examples"].append(
                    {"sub": triple.get("sub"), "rel": triple.get("rel"),
                     "obj": triple.get("obj"), "reason": reason})
            continue
        subj, pred, obj, label, fell_back = converted
        graph.add((subj, pred, obj, graph_iri))
        stats["emitted"] += 1
        if label != "resource":
            stats["literals_by_datatype"][label] = \
                stats["literals_by_datatype"].get(label, 0) + 1
            if fell_back:
                stats["literals_by_datatype"]["datatype_fallback"] = \
                    stats["literals_by_datatype"].get("datatype_fallback", 0) + 1
        # Provenance: one node per (sentence graph, triple) occurrence,
        # in the provenance graph. The sentence graph is part of the
        # hash: without it, the same fact in two sentences would share
        # one node, and a consumer could not tell which verification
        # status belongs to which sentence.
        status, gate_tier = triple_status(triple, results_by_key)
        node_iri = "urn:nef:triple:" + hashlib.sha1(
            f"{graph_iri.n3()} {subj.n3()} {pred.n3()} {obj.n3()}".encode(
                "utf-8")).hexdigest()
        node = URIRef(node_iri)
        graph.add((node, RDF.type, NEF.ExtractedTriple, prov_graph))
        graph.add((node, NEF.verificationStatus, Literal(status), prov_graph))
        graph.add((node, NEF.sourceSentence, graph_iri, prov_graph))
        graph.add((node, RDFS.label,
                   Literal(f"{subj.n3()} {pred.n3()} {obj.n3()}"), prov_graph))
        if gate_tier:
            graph.add((node, NEF.gateTier, Literal(gate_tier), prov_graph))
        stats["provenance_quads"] += 4 + (1 if gate_tier else 0)
    return graph, stats


# ---------------------------------------------------------------------------
# Input / CLI
# ---------------------------------------------------------------------------

def iter_records(path):
    """Yield records from a JSONL file or a single JSON document."""
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            doc = json.loads(stripped)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(doc, list):
                yield from doc
                return
            yield doc
            return
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"rdf_export: warning: line {lineno}: bad JSON ({exc}); "
                  "skipped", file=sys.stderr)
            yield {"__bad_line__": lineno}


def _same_file(a, b):
    """True when two paths identify the same file.

    os.path.samefile covers symlinks and hard links when both paths
    exist; when the output does not exist yet, compare resolved paths.
    """
    try:
        return os.path.samefile(a, b)
    except OSError:
        return Path(a).resolve() == Path(b).resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export NEF 2.0 pipeline output to RDF (N-Quads).")
    parser.add_argument("input", help="JSONL file or single JSON document "
                        "of pipeline-output records")
    parser.add_argument("-o", "--output", default=None,
                        help="N-Quads output file (default: stdout)")
    parser.add_argument("--ontology", default=str(DEFAULT_ONTOLOGY),
                        help="dbpedia.owl path (default: GSoC26/data/dbpedia.owl)")
    parser.add_argument("--no-ontology", action="store_true",
                        help="skip the ontology: shape-based typing only, "
                        "no range checks")
    parser.add_argument("--graph-base", default=DEFAULT_GRAPH_BASE,
                        help="base IRI for sentence/provenance graphs")
    parser.add_argument("--no-provenance", action="store_true",
                        help="omit the provenance graph")
    args = parser.parse_args(argv)

    if args.output and _same_file(args.input, args.output):
        # Opening the output truncates it before iter_records reads the
        # input, so -o <input> would erase the pipeline output and then
        # report 0 records. Refuse before touching either file.
        print(f"rdf_export: error: output {args.output} is the same file "
              f"as input {args.input}; refusing to overwrite the input",
              file=sys.stderr)
        return 2

    if args.no_ontology:
        ontology, n_props = {}, 0
    else:
        ontology, n_props = load_ontology(args.ontology)

    out = (open(args.output, "w", encoding="utf-8") if args.output
           else sys.stdout)
    summary = {"records": 0, "triples_in": 0, "emitted": 0, "skipped": {},
               "skipped_examples": [], "literals_by_datatype": {},
               "provenance_quads": 0, "sentence_graphs": 0,
               "ontology_properties": n_props,
               "ontology": None if args.no_ontology else args.ontology}
    try:
        for i, record in enumerate(iter_records(args.input), 1):
            if isinstance(record, dict) and "__bad_line__" in record:
                summary.setdefault("bad_lines", 0)
                summary["bad_lines"] += 1
                continue
            graph, stats = export_record(record, ontology,
                                         graph_base=args.graph_base,
                                         sentence_no=i)
            if args.no_provenance:
                prov = URIRef(f"{args.graph_base}#provenance")
                for quad in list(graph.quads((None, None, None, prov))):
                    graph.remove(quad)
                stats["provenance_quads"] = 0
            text = graph.serialize(format="nquads")
            if text:
                out.write(text if text.endswith("\n") else text + "\n")
            summary["records"] += 1
            summary["sentence_graphs"] += 1
            summary["triples_in"] += stats["triples_in"]
            summary["emitted"] += stats["emitted"]
            summary["provenance_quads"] += stats["provenance_quads"]
            for reason, count in stats["skipped"].items():
                summary["skipped"][reason] = \
                    summary["skipped"].get(reason, 0) + count
            summary["skipped_examples"].extend(stats["skipped_examples"][:10])
            for label, count in stats["literals_by_datatype"].items():
                summary["literals_by_datatype"][label] = \
                    summary["literals_by_datatype"].get(label, 0) + count
        summary["skipped_examples"] = summary["skipped_examples"][:10]
    finally:
        if args.output:
            out.close()
    print(json.dumps(summary, indent=1), file=sys.stderr)
    return 0 if summary["records"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
