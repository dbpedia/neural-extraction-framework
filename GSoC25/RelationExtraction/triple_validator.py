"""Lightweight, offline DBpedia predicate ontology loading and resolution.

Uses only Python's standard library and the local ``tbox.pkl`` /
``uri_domain_range.pkl`` artifacts co-located in this directory.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import pickle
import re
import sys
from decimal import Decimal, InvalidOperation

DBO_ONTOLOGY_PREFIX = "http://dbpedia.org/ontology/"
_LOCAL_NAME_RE = re.compile(r"^[a-z][A-Za-z0-9_]*$")
_WHITESPACE_RE = re.compile(r"\s+")
_DEFAULT_ONTOLOGY_DIR = Path(__file__).resolve().parent
_REQUIRED_COLUMNS = ("subject", "predicate", "object")
OUTPUT_COLUMNS = (
    "resolved_predicate_URI",
    "validation_status",
    "validation_reasons",
    "normalized_object",
)

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_MONTH_PATTERN = "|".join(_MONTHS)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DMY_DATE_RE = re.compile(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$")
_ENGLISH_MDY_RE = re.compile(
    rf"^({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?[,']?\s+(\d{{4}})$",
    re.IGNORECASE,
)
_ENGLISH_DMY_RE = re.compile(
    rf"^(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})[,']?\s+(\d{{4}})$",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    rf"^({_MONTH_PATTERN})[,']?\s+(\d{{4}})$",
    re.IGNORECASE,
)
_BARE_YEAR_OR_NUMERIC_RE = re.compile(r"^\d+$")


@dataclass(frozen=True)
class OntologyResources:
    """Filtered DBpedia property resources loaded from local pickle files."""

    label_to_uris: dict[str, tuple[str, ...]]
    valid_predicate_uris: frozenset[str]
    domain_range: dict[str, tuple[str, str]]


def _normalize_label(label: str) -> str:
    """Normalize a predicate label by collapsing whitespace/underscores and lowercasing."""
    if not isinstance(label, str):
        return ""
    return _WHITESPACE_RE.sub(" ", label.replace("_", " ")).strip().lower()


def _normalize_triple_part(value: str) -> str:
    """Normalize a triple component for duplicate comparison (case + whitespace only)."""
    return _WHITESPACE_RE.sub(" ", value).strip().lower()


def _format_valid_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def normalize_date_literal(value: str) -> str:
    """Conservatively normalize complete calendar dates to ``YYYY-MM-DD``.

    Supports ISO (``YYYY-MM-DD``), English (``April 1, 1976`` / ``1 April 1976``),
    malformed apostrophe (``April 1' 1976``), ordinal (``1st April 1976``),
    and numeric ``DD-MM-YYYY`` / ``DD/MM/YYYY`` dates (swapping only when the
    second field exceeds 12 and the first is at most 12).

    Validates real calendar dates with ``datetime.date`` so impossible dates
    (e.g. ``31 February 1987``) are returned unchanged. Preserves month-year
    values, bare four-digit years, leading-zero numeric identifiers, and all
    unrecognized text verbatim.
    """
    if not isinstance(value, str):
        return ""

    stripped = _WHITESPACE_RE.sub(" ", value).strip()
    if not stripped:
        return value

    # Preserve bare years and leading-zero numeric identifiers verbatim.
    if _BARE_YEAR_OR_NUMERIC_RE.fullmatch(stripped):
        return value

    # Preserve month-year values without inventing a day.
    if _MONTH_YEAR_RE.fullmatch(stripped):
        return value

    iso_match = _ISO_DATE_RE.fullmatch(stripped)
    if iso_match:
        year, month, day = (int(iso_match.group(i)) for i in (1, 2, 3))
        normalized = _format_valid_date(year, month, day)
        return normalized if normalized is not None else value

    dmy_match = _DMY_DATE_RE.fullmatch(stripped)
    if dmy_match:
        first, second, year = (int(dmy_match.group(i)) for i in (1, 2, 3))
        if second > 12 and first <= 12:
            month, day = first, second
        else:
            day, month = first, second
        normalized = _format_valid_date(year, month, day)
        return normalized if normalized is not None else value

    mdy_match = _ENGLISH_MDY_RE.fullmatch(stripped)
    if mdy_match:
        month = _MONTHS[mdy_match.group(1).lower()]
        day = int(mdy_match.group(2))
        year = int(mdy_match.group(3))
        normalized = _format_valid_date(year, month, day)
        return normalized if normalized is not None else value

    eng_dmy_match = _ENGLISH_DMY_RE.fullmatch(stripped)
    if eng_dmy_match:
        day = int(eng_dmy_match.group(1))
        month = _MONTHS[eng_dmy_match.group(2).lower()]
        year = int(eng_dmy_match.group(3))
        normalized = _format_valid_date(year, month, day)
        return normalized if normalized is not None else value

    return value

XSD_PREFIX = "http://www.w3.org/2001/XMLSchema#"
RDF_LANG_STRING = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString"


def _validate_datatype_literal(value: str, range_uri: str) -> bool | None:
    """Check whether a literal is compatible with a supported XSD datatype.

    Returns:
        True: value is compatible.
        False: value is incompatible.
        None: datatype is unsupported or cannot be checked.
    """
    datatype = range_uri.removeprefix(XSD_PREFIX)

    if range_uri == RDF_LANG_STRING:
        return True

    if not range_uri.startswith(XSD_PREFIX):
        return None

    if datatype == "string":
        return True

    if datatype == "date":
        normalized = normalize_date_literal(value)
        return bool(_ISO_DATE_RE.fullmatch(normalized)) and (
            _format_valid_date(*map(int, normalized.split("-"))) is not None
        )

    if datatype == "gYear":
        return bool(re.fullmatch(r"-?\d{4,}", value.strip()))

    if datatype in {"integer", "nonNegativeInteger", "positiveInteger"}:
        try:
            number = int(value.strip())
        except ValueError:
            return False

        if datatype == "nonNegativeInteger":
            return number >= 0
        if datatype == "positiveInteger":
            return number > 0
        return True

    if datatype in {"double", "float"}:
        stripped = value.strip()

        if stripped in {"INF", "-INF", "NaN"}:
            return True

        try:
            number = Decimal(stripped)
            return number.is_finite()
        except (InvalidOperation, ValueError):
            return False

    return None

def is_valid_predicate_uri(uri: str) -> bool:
    """Return True iff *uri* is a valid ASCII DBpedia ontology property URI.

    Accepts only ``http://dbpedia.org/ontology/<local_name>`` where
    ``<local_name>`` matches ``^[a-z][A-Za-z0-9_]*$``. This rejects class URIs
    (uppercase start), colon-prefixed names such as ``prov:Entity``, non-ASCII
    local names, wrong namespaces/schemes, and surrounding whitespace.
    """
    if not isinstance(uri, str) or not uri.startswith(DBO_ONTOLOGY_PREFIX):
        return False
    local_name = uri[len(DBO_ONTOLOGY_PREFIX) :]
    return _LOCAL_NAME_RE.fullmatch(local_name) is not None


def _load_pickle(path: Path) -> object:
    with path.open("rb") as fh:
        return pickle.load(fh)


def load_ontology_resources(base_dir: Path | str | None = None) -> OntologyResources:
    """Load and filter ``tbox.pkl`` and ``uri_domain_range.pkl``.

    Paths are resolved relative to this module's directory when *base_dir* is
    not provided. Raises ``FileNotFoundError`` if either file is missing and
    ``ValueError`` if a pickle does not match the expected structure.
    """
    ontology_dir = Path(base_dir) if base_dir is not None else _DEFAULT_ONTOLOGY_DIR
    tbox_path = ontology_dir / "tbox.pkl"
    udr_path = ontology_dir / "uri_domain_range.pkl"

    raw_tbox = _load_pickle(tbox_path)
    if not isinstance(raw_tbox, dict):
        raise ValueError(f"Expected dict in {tbox_path}, got {type(raw_tbox).__name__}")

    raw_udr = _load_pickle(udr_path)
    if not isinstance(raw_udr, dict):
        raise ValueError(f"Expected dict in {udr_path}, got {type(raw_udr).__name__}")

    label_sets: dict[str, set[str]] = defaultdict(set)
    valid_uris: set[str] = set()

    for raw_label, uris in raw_tbox.items():
        if not isinstance(raw_label, str):
            raise ValueError(
                f"Expected string label key in {tbox_path}, got {type(raw_label).__name__}"
            )
        if not isinstance(uris, (set, frozenset, list, tuple)):
            raise ValueError(
                f"Expected collection of URIs for label {raw_label!r} in {tbox_path}, "
                f"got {type(uris).__name__}"
            )
        norm_label = _normalize_label(raw_label)
        if not norm_label:
            continue
        for uri in uris:
            if is_valid_predicate_uri(uri):
                label_sets[norm_label].add(uri)
                valid_uris.add(uri)

    label_to_uris = {
        label: tuple(sorted(uris)) for label, uris in label_sets.items() if uris
    }

    domain_range: dict[str, tuple[str, str]] = {}
    for uri, meta in raw_udr.items():
        if not isinstance(uri, str):
            raise ValueError(
                f"Expected string URI key in {udr_path}, got {type(uri).__name__}"
            )
        if not isinstance(meta, dict):
            raise ValueError(
                f"Expected metadata dict for URI {uri!r} in {udr_path}, "
                f"got {type(meta).__name__}"
            )
        if not is_valid_predicate_uri(uri):
            continue
        domain = str(meta.get("domain", "") or "")
        range_ = str(meta.get("range", "") or "")
        domain_range[uri] = (domain, range_)
        valid_uris.add(uri)

    return OntologyResources(
        label_to_uris=label_to_uris,
        valid_predicate_uris=frozenset(valid_uris),
        domain_range=domain_range,
    )


def resolve_predicate(
    label: str,
    resources: OntologyResources,
    *,
    predicate_uri: str | None = None,
) -> tuple[str | None, str, tuple[str, ...]]:
    """Resolve a predicate label (or validate a supplied predicate URI).

    When *predicate_uri* is non-empty after stripping whitespace, it is
    validated independently without falling back to *label*. Blank or ``None``
    values fall back to resolving *label* (to accommodate empty CSV cells).

    Returns ``(resolved_uri, status, candidates)`` where *status* is one of:
    - ``"mapped"``: exactly one valid, known candidate URI
    - ``"ambiguous"``: multiple valid candidate URIs (none chosen arbitrarily)
    - ``"invalid_uri"``: supplied *predicate_uri* failed URI syntax validation
    - ``"unmapped"``: syntactically valid URI or label not found in *resources*
    """
    if isinstance(predicate_uri, str) and predicate_uri.strip():
        candidate = predicate_uri.strip()
        if not is_valid_predicate_uri(candidate):
            return (None, "invalid_uri", ())
        if candidate in resources.valid_predicate_uris:
            return (candidate, "mapped", (candidate,))
        return (None, "unmapped", ())

    norm_label = _normalize_label(label)
    if not norm_label:
        return (None, "unmapped", ())

    candidates = resources.label_to_uris.get(norm_label, ())
    if len(candidates) == 1:
        return (candidates[0], "mapped", candidates)
    if len(candidates) > 1:
        return (None, "ambiguous", candidates)
    return (None, "unmapped", ())


def _paths_refer_to_same_file(first: Path, second: Path) -> bool:
    if first.resolve() == second.resolve():
        return True
    if first.exists() and second.exists():
        try:
            return first.samefile(second)
        except OSError:
            return False
    return False


def _validate_row(
    row: dict[str, str],
    resources: OntologyResources,
    *,
    subj_col: str,
    pred_col: str,
    obj_col: str,
    pred_uri_col: str | None,
    seen_triples: set[tuple[str, str, str]] | None = None,
) -> tuple[str, str, str, str]:
    subject = str(row.get(subj_col) or "")
    predicate = str(row.get(pred_col) or "")
    obj = str(row.get(obj_col) or "")
    raw_pred_uri = str(row.get(pred_uri_col) or "") if pred_uri_col is not None else None

    reasons: list[str] = []
    has_error = False

    if not subject.strip():
        reasons.append("empty_subject")
        has_error = True
    if not predicate.strip():
        reasons.append("empty_predicate")
        has_error = True
    if not obj.strip():
        reasons.append("empty_object")
        has_error = True

    normalized_object = normalize_date_literal(obj) if obj.strip() else obj
    if obj.strip() and normalized_object.strip() != obj.strip():
        reasons.append(f"date_normalized:{obj.strip()}->{normalized_object}")

    if pred_uri_col is not None and not raw_pred_uri.strip():
        reasons.append("missing_predicate_uri")

    resolved_uri, pred_status, candidates = resolve_predicate(
        predicate,
        resources,
        predicate_uri=raw_pred_uri,
    )

    # Validate object literals against the predicate's known datatype range.
    if resolved_uri and obj.strip():
        domain_range = resources.domain_range.get(resolved_uri)

        if domain_range:
            _, range_uri = domain_range

            # Resource objects are not datatype literals.
            object_uri_col = next(
                (
                    key for key in row
                    if key.strip().lower() == "object_uri"
                ),
                None,
            )
            object_uri = str(row.get(object_uri_col) or "").strip() if object_uri_col else ""

            is_resource = object_uri.startswith(
                ("http://", "https://", "urn:")
            ) or obj.strip().startswith(
                ("http://", "https://", "urn:")
            )

            if not is_resource:
                datatype_result = _validate_datatype_literal(
                    normalized_object,
                    range_uri,
                )

                if datatype_result is False:
                    datatype_name = range_uri.rsplit("#", 1)[-1]
                    reasons.append(
                        f"range_datatype_mismatch:expected={datatype_name}"
                    )

    if pred_status == "invalid_uri":
        reasons.append(f"invalid_predicate_uri:{raw_pred_uri.strip()}")
        has_error = True
    elif pred_status == "ambiguous":
        reasons.append("ambiguous_predicate:" + "|".join(candidates))
    elif pred_status == "unmapped":
        if raw_pred_uri is not None and raw_pred_uri.strip():
            reasons.append(f"unmapped_predicate_uri:{raw_pred_uri.strip()}")
        elif predicate.strip():
            reasons.append("unmapped_predicate")

    if seen_triples is not None and not has_error:
        triple_key = (
            _normalize_triple_part(subject),
            _normalize_triple_part(predicate),
            _normalize_triple_part(obj),
        )
        if triple_key in seen_triples:
            reasons.append("duplicate_triple")
        else:
            seen_triples.add(triple_key)

    if has_error:
        status = "invalid"
    elif reasons:
        status = "warning"
    else:
        status = "valid"

    return (resolved_uri or "", status, ";".join(reasons), normalized_object)


def validate_csv(
    input_path: Path | str,
    output_path: Path | str,
    resources: OntologyResources | None = None,
) -> dict[str, object]:
    """Validate a triples CSV file and write an enriched copy to *output_path*.

    Preserves all original columns and values verbatim and appends
    ``resolved_predicate_URI``, ``validation_status``, ``validation_reasons``,
    and ``normalized_object``. Never overwrites *input_path*.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)

    if _paths_refer_to_same_file(in_path, out_path):
        raise ValueError("Input and output paths must not be identical")

    if resources is None:
        resources = load_ontology_resources()

    with in_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"CSV file is missing a header row: {in_path}")

        fieldnames = list(reader.fieldnames)
        lower_to_col: dict[str, str] = {}
        for col in fieldnames:
            key = col.strip().lower()
            if key not in lower_to_col:
                lower_to_col[key] = col

        missing = [col for col in _REQUIRED_COLUMNS if col not in lower_to_col]
        if missing:
            raise ValueError(
                f"Missing required CSV column(s): {', '.join(missing)}"
            )

        collisions = [col for col in OUTPUT_COLUMNS if col in fieldnames]
        if collisions:
            raise ValueError(
                f"Output column(s) already exist in input CSV: {', '.join(collisions)}"
            )

        subj_col = lower_to_col["subject"]
        pred_col = lower_to_col["predicate"]
        obj_col = lower_to_col["object"]
        pred_uri_col = lower_to_col.get("predicate_uri")

        rows = list(reader)

    status_counts = {"valid": 0, "warning": 0, "invalid": 0}
    seen_triples: set[tuple[str, str, str]] = set()
    out_fieldnames = [*fieldnames, *OUTPUT_COLUMNS]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fieldnames, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            resolved_uri, status, reasons, normalized_object = _validate_row(
                row,
                resources,
                subj_col=subj_col,
                pred_col=pred_col,
                obj_col=obj_col,
                pred_uri_col=pred_uri_col,
                seen_triples=seen_triples,
            )
            status_counts[status] += 1
            enriched = dict(row)
            enriched["resolved_predicate_URI"] = resolved_uri
            enriched["validation_status"] = status
            enriched["validation_reasons"] = reasons
            enriched["normalized_object"] = normalized_object
            writer.writerow(enriched)

    return {
        "total_rows": len(rows),
        "status_counts": status_counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate triple quality in a CSV file using local DBpedia ontology pickles."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--output", required=True, help="Path to output CSV file")
    parser.add_argument(
        "--ontology-dir",
        default=None,
        help="Optional directory containing tbox.pkl and uri_domain_range.pkl",
    )
    args = parser.parse_args(argv)

    try:
        resources = load_ontology_resources(args.ontology_dir)
        summary = validate_csv(args.input, args.output, resources=resources)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
