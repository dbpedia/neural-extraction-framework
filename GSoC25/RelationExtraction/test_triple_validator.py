"""Offline unit tests for predicate ontology loading and resolution."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

from GSoC25.RelationExtraction.triple_validator import (
    OUTPUT_COLUMNS,
    _validate_datatype_literal,
    is_valid_predicate_uri,
    load_ontology_resources,
    main,
    normalize_date_literal,
    resolve_predicate,
    validate_csv,
)


class PredicateValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.resources = load_ontology_resources()

    def test_resources_loaded_and_filtered(self) -> None:
        self.assertGreater(len(self.resources.label_to_uris), 0)
        self.assertGreater(len(self.resources.valid_predicate_uris), 0)
        self.assertGreater(len(self.resources.domain_range), 0)
        for uri in self.resources.valid_predicate_uris:
            self.assertTrue(is_valid_predicate_uri(uri), f"Invalid URI leaked: {uri}")

    def test_is_valid_predicate_uri(self) -> None:
        self.assertTrue(is_valid_predicate_uri("http://dbpedia.org/ontology/birthPlace"))
        self.assertTrue(is_valid_predicate_uri("http://dbpedia.org/ontology/knownFor"))
        self.assertFalse(is_valid_predicate_uri("http://dbpedia.org/ontology/ScreenWriter"))
        self.assertFalse(is_valid_predicate_uri("http://dbpedia.org/ontology/prov:Entity"))
        self.assertFalse(is_valid_predicate_uri("https://dbpedia.org/ontology/birthPlace"))
        self.assertFalse(is_valid_predicate_uri("http://dbpedia.org/resource/Albert_Einstein"))
        self.assertFalse(is_valid_predicate_uri("http://dbpedia.org/ontology/عمارت"))
        self.assertFalse(is_valid_predicate_uri(" http://dbpedia.org/ontology/birthPlace"))
        self.assertFalse(is_valid_predicate_uri("http://dbpedia.org/ontology/birthPlace\n"))
        self.assertFalse(is_valid_predicate_uri(""))

    def test_inception_is_unmapped(self) -> None:
        uri, status, candidates = resolve_predicate("inception", self.resources)
        self.assertIsNone(uri)
        self.assertEqual(status, "unmapped")
        self.assertEqual(candidates, ())

    def test_performer_is_ambiguous(self) -> None:
        uri, status, candidates = resolve_predicate("performer", self.resources)
        self.assertIsNone(uri)
        self.assertEqual(status, "ambiguous")
        self.assertEqual(
            candidates,
            (
                "http://dbpedia.org/ontology/artist",
                "http://dbpedia.org/ontology/performer",
            ),
        )

    def test_unknown_predicate_is_unmapped(self) -> None:
        uri, status, candidates = resolve_predicate(
            "totally_unknown_relation_xyz", self.resources
        )
        self.assertIsNone(uri)
        self.assertEqual(status, "unmapped")
        self.assertEqual(candidates, ())

    def test_screenwriter_class_not_accepted(self) -> None:
        uri, status, candidates = resolve_predicate("screenwriter", self.resources)
        self.assertIsNone(uri)
        self.assertEqual(status, "unmapped")
        self.assertEqual(candidates, ())

        uri2, status2, candidates2 = resolve_predicate(
            "screenwriter",
            self.resources,
            predicate_uri="http://dbpedia.org/ontology/ScreenWriter",
        )
        self.assertIsNone(uri2)
        self.assertEqual(status2, "invalid_uri")
        self.assertEqual(candidates2, ())

    def test_prov_entity_rejected(self) -> None:
        self.assertFalse(
            is_valid_predicate_uri("http://dbpedia.org/ontology/prov:Entity")
        )
        uri, status, candidates = resolve_predicate(
            "known for",
            self.resources,
            predicate_uri="http://dbpedia.org/ontology/prov:Entity",
        )
        self.assertIsNone(uri)
        self.assertEqual(status, "invalid_uri")
        self.assertEqual(candidates, ())

    def test_supplied_valid_predicate_uri_validated_independently(self) -> None:
        uri, status, candidates = resolve_predicate(
            "unmapped_label_text",
            self.resources,
            predicate_uri="http://dbpedia.org/ontology/birthPlace",
        )
        self.assertEqual(uri, "http://dbpedia.org/ontology/birthPlace")
        self.assertEqual(status, "mapped")
        self.assertEqual(candidates, ("http://dbpedia.org/ontology/birthPlace",))

    def test_whitespace_and_underscore_normalization(self) -> None:
        for raw_label in ("known_for", "  KNOWN   FOR  ", "Known__For\t"):
            with self.subTest(raw_label=raw_label):
                uri, status, candidates = resolve_predicate(raw_label, self.resources)
                self.assertEqual(uri, "http://dbpedia.org/ontology/knownFor")
                self.assertEqual(status, "mapped")
                self.assertEqual(candidates, ("http://dbpedia.org/ontology/knownFor",))

        uri, status, candidates = resolve_predicate("  birth_place  ", self.resources)
        self.assertEqual(uri, "http://dbpedia.org/ontology/birthPlace")
        self.assertEqual(status, "mapped")
        self.assertEqual(candidates, ("http://dbpedia.org/ontology/birthPlace",))

    def test_syntactically_valid_unknown_predicate_uri_is_unmapped(self) -> None:
        uri, status, candidates = resolve_predicate(
            "known for",
            self.resources,
            predicate_uri="http://dbpedia.org/ontology/doesNotExist",
        )
        self.assertIsNone(uri)
        self.assertEqual(status, "unmapped")
        self.assertEqual(candidates, ())

    def test_empty_whitespace_and_none_labels_are_unmapped(self) -> None:
        for raw_label in ("", "   \t\n ", None):
            with self.subTest(raw_label=raw_label):
                uri, status, candidates = resolve_predicate(raw_label, self.resources)
                self.assertIsNone(uri)
                self.assertEqual(status, "unmapped")
                self.assertEqual(candidates, ())

    def test_blank_predicate_uri_falls_back_to_label(self) -> None:
        for blank_uri in (None, "", "   \t "):
            with self.subTest(blank_uri=blank_uri):
                uri, status, candidates = resolve_predicate(
                    "known_for",
                    self.resources,
                    predicate_uri=blank_uri,
                )
                self.assertEqual(uri, "http://dbpedia.org/ontology/knownFor")
                self.assertEqual(status, "mapped")
                self.assertEqual(candidates, ("http://dbpedia.org/ontology/knownFor",))

    def test_case_fold_collision_diseasesdb_is_ambiguous(self) -> None:
        for raw_label in ("diseasesDb", "DiseasesDB"):
            with self.subTest(raw_label=raw_label):
                uri, status, candidates = resolve_predicate(raw_label, self.resources)
                self.assertIsNone(uri)
                self.assertEqual(status, "ambiguous")
                self.assertEqual(
                    candidates,
                    (
                        "http://dbpedia.org/ontology/diseasesDB",
                        "http://dbpedia.org/ontology/diseasesDb",
                    ),
                )

    def test_udr_only_predicate_uri_accepted(self) -> None:
        udr_only = "http://dbpedia.org/ontology/acquirementDate"
        self.assertIn(udr_only, self.resources.domain_range)
        self.assertNotIn(
            udr_only,
            {u for uris in self.resources.label_to_uris.values() for u in uris},
        )
        uri, status, candidates = resolve_predicate(
            "unmapped_label",
            self.resources,
            predicate_uri=udr_only,
        )
        self.assertEqual(uri, udr_only)
        self.assertEqual(status, "mapped")
        self.assertEqual(candidates, (udr_only,))

    def test_missing_ontology_dir_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                load_ontology_resources(Path(tmpdir) / "missing")

    def test_malformed_ontology_pickles_raise_value_error(self) -> None:
        cases = [
            ("non_dict_tbox", ["not", "a", "dict"], {}),
            ("non_collection_tbox_value", {"label": "http://dbpedia.org/ontology/foo"}, {}),
            ("non_string_tbox_key", {123: {"http://dbpedia.org/ontology/foo"}}, {}),
            ("non_dict_udr", {}, ["not", "a", "dict"]),
            ("non_dict_udr_meta", {}, {"http://dbpedia.org/ontology/foo": "bad"}),
            ("non_string_udr_key", {}, {123: {"domain": "", "range": ""}}),
        ]
        for name, tbox_obj, udr_obj in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                with (tmp / "tbox.pkl").open("wb") as fh:
                    pickle.dump(tbox_obj, fh)
                with (tmp / "uri_domain_range.pkl").open("wb") as fh:
                    pickle.dump(udr_obj, fh)
                with self.assertRaises(ValueError):
                    load_ontology_resources(tmp)


class CsvValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.resources = load_ontology_resources()

    def _write_csv(
        self,
        path: Path,
        fieldnames: list[str],
        rows: list[list[str]],
        *,
        encoding: str = "utf-8",
    ) -> None:
        with path.open("w", encoding=encoding, newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(fieldnames)
            writer.writerows(rows)

    def _read_csv(self, path: Path) -> tuple[list[str], list[dict[str, str]]]:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames is not None
            return list(reader.fieldnames), list(reader)

    def test_simple_spo_format_and_value_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "input.csv"
            out_path = tmp / "output.csv"
            self._write_csv(
                in_path,
                ["Subject", "Predicate", "Object"],
                [
                    ["Albert Einstein", "known_for", "Relativity"],
                    ["Vito", "performer", "Marlon Brando"],
                    ["Apple", "inception", "April 1' 1976"],
                ],
            )
            original_bytes = in_path.read_bytes()

            summary = validate_csv(in_path, out_path, resources=self.resources)

            self.assertEqual(in_path.read_bytes(), original_bytes)
            self.assertEqual(
                summary,
                {
                    "total_rows": 3,
                    "status_counts": {"valid": 1, "warning": 2, "invalid": 0},
                },
            )
            fieldnames, rows = self._read_csv(out_path)
            self.assertEqual(
                fieldnames,
                ["Subject", "Predicate", "Object", *OUTPUT_COLUMNS],
            )
            # Original values preserved verbatim.
            self.assertEqual(rows[0]["Predicate"], "known_for")
            self.assertEqual(
                rows[0]["resolved_predicate_URI"],
                "http://dbpedia.org/ontology/knownFor",
            )
            self.assertEqual(rows[0]["validation_status"], "valid")
            self.assertEqual(rows[0]["validation_reasons"], "")

            self.assertEqual(rows[1]["resolved_predicate_URI"], "")
            self.assertEqual(rows[1]["validation_status"], "warning")
            self.assertEqual(
                rows[1]["validation_reasons"],
                "ambiguous_predicate:http://dbpedia.org/ontology/artist|http://dbpedia.org/ontology/performer",
            )

            self.assertEqual(rows[2]["Object"], "April 1' 1976")
            self.assertEqual(rows[2]["normalized_object"], "1976-04-01")
            self.assertEqual(rows[2]["resolved_predicate_URI"], "")
            self.assertEqual(rows[2]["validation_status"], "warning")
            self.assertEqual(
                rows[2]["validation_reasons"],
                "date_normalized:April 1' 1976->1976-04-01;unmapped_predicate",
            )

    def test_generated_triples_format_with_uri_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "generated.csv"
            out_path = tmp / "validated.csv"
            self._write_csv(
                in_path,
                [
                    "",
                    "subject",
                    "predicate",
                    "object",
                    "subject_URI",
                    "predicate_URI",
                    "object_URI",
                ],
                [
                    [
                        "0",
                        "Joseph R. Biden",
                        "Member of",
                        "Democratic Party",
                        "https://dbpedia.org/resource/Joseph_R._Biden",
                        "http://dbpedia.org/ontology/member",
                        "https://dbpedia.org/resource/Democratic_Party_(United_States)",
                    ],
                    [
                        "1",
                        "Joseph R. Biden",
                        "Incorporated into",
                        "Infrastructure Investment and Jobs Act",
                        "https://dbpedia.org/resource/Joseph_R._Biden",
                        "http://dbpedia.org/ontology/prov:Entity",
                        "https://dbpedia.org/resource/Infrastructure_Investment_and_Jobs_Act_of_2009",
                    ],
                    [
                        "2",
                        "Albert Einstein",
                        "known_for",
                        "Relativity",
                        "https://dbpedia.org/resource/Albert_Einstein",
                        "",
                        "https://dbpedia.org/resource/Theory_of_relativity",
                    ],
                    [
                        "3",
                        "Joseph R. Biden",
                        "Defeated in presidential election by",
                        "Donald Trump",
                        "https://dbpedia.org/resource/Joseph_R._Biden",
                        "",
                        "https://dbpedia.org/resource/Donald_Trump",
                    ],
                    [
                        "4",
                        "A",
                        "rel",
                        "B",
                        "https://dbpedia.org/resource/A",
                        "http://dbpedia.org/ontology/doesNotExist",
                        "https://dbpedia.org/resource/B",
                    ],
                ],
            )

            summary = validate_csv(in_path, out_path, resources=self.resources)

            self.assertEqual(
                summary,
                {
                    "total_rows": 5,
                    "status_counts": {"valid": 1, "warning": 3, "invalid": 1},
                },
            )
            fieldnames, rows = self._read_csv(out_path)
            self.assertEqual(
                fieldnames,
                [
                    "",
                    "subject",
                    "predicate",
                    "object",
                    "subject_URI",
                    "predicate_URI",
                    "object_URI",
                    *OUTPUT_COLUMNS,
                ],
            )
            # Row 0: valid URI preserved.
            self.assertEqual(rows[0][""], "0")
            self.assertEqual(rows[0]["validation_status"], "valid")
            self.assertEqual(
                rows[0]["resolved_predicate_URI"],
                "http://dbpedia.org/ontology/member",
            )
            # Row 1: prov:Entity flagged as invalid_predicate_uri.
            self.assertEqual(rows[1]["validation_status"], "invalid")
            self.assertEqual(rows[1]["resolved_predicate_URI"], "")
            self.assertEqual(
                rows[1]["validation_reasons"],
                "invalid_predicate_uri:http://dbpedia.org/ontology/prov:Entity",
            )
            # Row 2: blank predicate_URI reported AND falls back to label resolution.
            self.assertEqual(rows[2]["validation_status"], "warning")
            self.assertEqual(
                rows[2]["resolved_predicate_URI"],
                "http://dbpedia.org/ontology/knownFor",
            )
            self.assertEqual(rows[2]["validation_reasons"], "missing_predicate_uri")
            # Row 3: blank predicate_URI + unmapped label.
            self.assertEqual(rows[3]["validation_status"], "warning")
            self.assertEqual(rows[3]["resolved_predicate_URI"], "")
            self.assertEqual(
                rows[3]["validation_reasons"],
                "missing_predicate_uri;unmapped_predicate",
            )
            # Row 4: syntactically valid unknown predicate URI.
            self.assertEqual(rows[4]["validation_status"], "warning")
            self.assertEqual(rows[4]["resolved_predicate_URI"], "")
            self.assertEqual(
                rows[4]["validation_reasons"],
                "unmapped_predicate_uri:http://dbpedia.org/ontology/doesNotExist",
            )

    def test_missing_subject_predicate_object_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "missing.csv"
            out_path = tmp / "out.csv"
            self._write_csv(
                in_path,
                ["Subject", "Predicate", "Object"],
                [
                    ["", "known_for", "Relativity"],
                    ["Albert Einstein", "   ", "Relativity"],
                    ["Albert Einstein", "known_for", ""],
                    ["", "", ""],
                ],
            )

            summary = validate_csv(in_path, out_path, resources=self.resources)

            self.assertEqual(
                summary,
                {
                    "total_rows": 4,
                    "status_counts": {"valid": 0, "warning": 0, "invalid": 4},
                },
            )
            _, rows = self._read_csv(out_path)
            self.assertEqual(rows[0]["validation_reasons"], "empty_subject")
            self.assertEqual(rows[1]["validation_reasons"], "empty_predicate")
            self.assertEqual(rows[2]["validation_reasons"], "empty_object")
            self.assertEqual(
                rows[3]["validation_reasons"],
                "empty_subject;empty_predicate;empty_object",
            )

    def test_case_insensitive_headers_and_utf8_bom(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "bom.csv"
            out_path = tmp / "out.csv"
            self._write_csv(
                in_path,
                ["SUBJECT", "pReDiCaTe", "ObJeCt", "PREDICATE_uri"],
                [["Albert Einstein", "known_for", "Relativity", ""]],
                encoding="utf-8-sig",
            )

            summary = validate_csv(in_path, out_path, resources=self.resources)

            self.assertEqual(summary["total_rows"], 1)
            fieldnames, rows = self._read_csv(out_path)
            self.assertEqual(fieldnames[0], "SUBJECT")
            self.assertFalse(any(name.startswith("\ufeff") for name in fieldnames))
            self.assertEqual(
                rows[0]["resolved_predicate_URI"],
                "http://dbpedia.org/ontology/knownFor",
            )
            self.assertEqual(rows[0]["validation_reasons"], "missing_predicate_uri")

    def test_invalid_headers_raise_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_path = tmp / "out.csv"

            missing_col = tmp / "missing_col.csv"
            self._write_csv(missing_col, ["Subject", "Predicate"], [["A", "B"]])
            with self.assertRaisesRegex(ValueError, "object"):
                validate_csv(missing_col, out_path, resources=self.resources)

            empty_file = tmp / "empty.csv"
            empty_file.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "header"):
                validate_csv(empty_file, out_path, resources=self.resources)

            collision = tmp / "collision.csv"
            self._write_csv(
                collision,
                ["Subject", "Predicate", "Object", "validation_status"],
                [["A", "known_for", "B", "valid"]],
            )
            with self.assertRaisesRegex(ValueError, "validation_status"):
                validate_csv(collision, out_path, resources=self.resources)

    def test_rejects_identical_input_and_output_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "same.csv"
            self._write_csv(
                in_path,
                ["Subject", "Predicate", "Object"],
                [["Albert Einstein", "known_for", "Relativity"]],
            )
            original_bytes = in_path.read_bytes()

            with self.assertRaises(ValueError):
                validate_csv(in_path, in_path, resources=self.resources)

            non_canonical = tmp / "." / "same.csv"
            with self.assertRaises(ValueError):
                validate_csv(in_path, non_canonical, resources=self.resources)

            self.assertEqual(in_path.read_bytes(), original_bytes)

    def test_cli_main_and_module_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "in.csv"
            out_main = tmp / "out_main.csv"
            out_mod = tmp / "out_mod.csv"
            self._write_csv(
                in_path,
                ["Subject", "Predicate", "Object"],
                [["Albert Einstein", "known_for", "Relativity"]],
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--input", str(in_path), "--output", str(out_main)])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["total_rows"], 1)
            self.assertTrue(out_main.exists())

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "GSoC25.RelationExtraction.triple_validator",
                    "--input",
                    str(in_path),
                    "--output",
                    str(out_mod),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["status_counts"]["valid"], 1)
            self.assertTrue(out_mod.exists())

            bad_rc = main(["--input", str(in_path), "--output", str(in_path)])
            self.assertEqual(bad_rc, 1)

    def test_duplicate_detection_exact_case_whitespace_and_non_adjacent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "dups.csv"
            out_path = tmp / "out.csv"
            input_rows = [
                ["Albert Einstein", "known_for", "Relativity"],
                ["Marie Curie", "known_for", "Radium"],
                ["Albert Einstein", "known_for", "Relativity"],
                ["albert einstein", "KNOWN_FOR", "relativity"],
                ["  Albert   Einstein\t", " known_for  ", "  Relativity "],
                ["Marie   Curie", "known_for", "Radium"],
                ["Albert Einstein", "known_for", "Photoelectric effect"],
                ["Albert Einstein", "birth_place", "Relativity"],
                ["Albert Einstein", "known_for", "General Relativity"],
            ]
            self._write_csv(
                in_path,
                ["Subject", "Predicate", "Object"],
                input_rows,
            )
            original_bytes = in_path.read_bytes()

            summary = validate_csv(in_path, out_path, resources=self.resources)

            self.assertEqual(in_path.read_bytes(), original_bytes)
            self.assertEqual(
                summary,
                {
                    "total_rows": 9,
                    "status_counts": {"valid": 5, "warning": 4, "invalid": 0},
                },
            )
            _, rows = self._read_csv(out_path)
            self.assertEqual(len(rows), 9)

            # Original row values are preserved verbatim.
            for idx, expected in enumerate(input_rows):
                self.assertEqual(
                    [rows[idx]["Subject"], rows[idx]["Predicate"], rows[idx]["Object"]],
                    expected,
                )

            # First occurrences stay valid with no reasons.
            for idx in (0, 1, 6, 7, 8):
                self.assertEqual(rows[idx]["validation_status"], "valid")
                self.assertEqual(rows[idx]["validation_reasons"], "")

            # Exact, case-variant, whitespace-variant, and non-adjacent duplicates flagged.
            for idx in (2, 3, 4, 5):
                self.assertEqual(rows[idx]["validation_status"], "warning")
                self.assertEqual(rows[idx]["validation_reasons"], "duplicate_triple")

    def test_duplicate_detection_appends_to_existing_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "warn_dups.csv"
            out_path = tmp / "out.csv"
            self._write_csv(
                in_path,
                ["Subject", "Predicate", "Object"],
                [
                    ["Apple", "inception", "April 1' 1976"],
                    ["apple", "INCEPTION", "april  1' 1976"],
                ],
            )

            summary = validate_csv(in_path, out_path, resources=self.resources)

            self.assertEqual(
                summary,
                {
                    "total_rows": 2,
                    "status_counts": {"valid": 0, "warning": 2, "invalid": 0},
                },
            )
            _, rows = self._read_csv(out_path)
            self.assertEqual(
                rows[0]["validation_reasons"],
                "date_normalized:April 1' 1976->1976-04-01;unmapped_predicate",
            )
            self.assertEqual(
                rows[1]["validation_reasons"],
                "date_normalized:april  1' 1976->1976-04-01;unmapped_predicate;duplicate_triple",
            )

    def test_empty_and_invalid_rows_not_treated_as_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_path = tmp / "invalid_dups.csv"
            out_path = tmp / "out.csv"
            self._write_csv(
                in_path,
                ["subject", "predicate", "object", "predicate_URI"],
                [
                    ["", "known_for", "Relativity", "http://dbpedia.org/ontology/knownFor"],
                    ["", "known_for", "Relativity", "http://dbpedia.org/ontology/knownFor"],
                    ["Albert Einstein", "known_for", "Relativity", "http://dbpedia.org/ontology/prov:Entity"],
                    ["Albert Einstein", "known_for", "Relativity", "http://dbpedia.org/ontology/knownFor"],
                ],
            )

            summary = validate_csv(in_path, out_path, resources=self.resources)

            self.assertEqual(
                summary,
                {
                    "total_rows": 4,
                    "status_counts": {"valid": 1, "warning": 0, "invalid": 3},
                },
            )
            _, rows = self._read_csv(out_path)
            self.assertEqual(rows[0]["validation_reasons"], "empty_subject")
            self.assertEqual(rows[1]["validation_reasons"], "empty_subject")
            self.assertEqual(
                rows[2]["validation_reasons"],
                "invalid_predicate_uri:http://dbpedia.org/ontology/prov:Entity",
            )
            # Row 2 was invalid, so valid Row 3 must not be flagged as a duplicate.
            self.assertEqual(rows[3]["validation_status"], "valid")
            self.assertEqual(rows[3]["validation_reasons"], "")


def test_csv_date_normalization_preserves_original_and_flags_change(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / "dates.csv"
        out_path = tmp / "out.csv"
        self._write_csv(
            in_path,
            ["Subject", "Predicate", "Object"],
            [
                ["Event A", "birth_date", "1976-04-01"],
                ["Event B", "birth_date", "April 1, 1976"],
                ["Event C", "birth_date", "31 February 1987"],
                ["Event D", "birth_date", "August 1991"],
                ["Event E", "birth_date", "1835"],
                ["Event F", "birth_date", "01325"],
                ["Event G", "known_for", "Theory of Relativity"],
            ],
        )
        original_bytes = in_path.read_bytes()

        summary = validate_csv(in_path, out_path, resources=self.resources)

        self.assertEqual(in_path.read_bytes(), original_bytes)
        self.assertEqual(
            summary,
            {
                "total_rows": 7,
                "status_counts": {"valid": 2, "warning": 5, "invalid": 0},
            },
        )

        _, rows = self._read_csv(out_path)

        self.assertEqual(rows[0]["Object"], "1976-04-01")
        self.assertEqual(rows[0]["normalized_object"], "1976-04-01")
        self.assertEqual(rows[0]["validation_status"], "valid")
        self.assertEqual(rows[0]["validation_reasons"], "")

        self.assertEqual(rows[1]["Object"], "April 1, 1976")
        self.assertEqual(rows[1]["normalized_object"], "1976-04-01")
        self.assertEqual(rows[1]["validation_status"], "warning")
        self.assertEqual(
            rows[1]["validation_reasons"],
            "date_normalized:April 1, 1976->1976-04-01",
        )

        for index in (2, 3, 4, 5):
            self.assertEqual(rows[index]["validation_status"], "warning")
            self.assertIn(
                "range_datatype_mismatch:expected=date",
                rows[index]["validation_reasons"],
            )

        self.assertEqual(rows[2]["Object"], "31 February 1987")
        self.assertEqual(rows[2]["normalized_object"], "31 February 1987")
        self.assertEqual(rows[3]["normalized_object"], "August 1991")
        self.assertEqual(rows[4]["normalized_object"], "1835")
        self.assertEqual(rows[5]["normalized_object"], "01325")

        self.assertEqual(rows[6]["normalized_object"], "Theory of Relativity")
        self.assertEqual(rows[6]["validation_reasons"], "")


class DateNormalizationTests(unittest.TestCase):
    def test_supported_complete_date_formats(self) -> None:
        cases = [
            ("1976-04-01", "1976-04-01"),
            ("April 1, 1976", "1976-04-01"),
            ("April 1' 1976", "1976-04-01"),
            ("1st April 1976", "1976-04-01"),
            ("April 1st, 1976", "1976-04-01"),
            ("27 February 1987", "1987-02-27"),
            ("27-02-1987", "1987-02-27"),
            ("27/02/1987", "1987-02-27"),
            ("04/27/1976", "1976-04-27"),
            ("February 29, 2024", "2024-02-29"),
            ("  april   1'  1976  ", "1976-04-01"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_date_literal(raw), expected)

    def test_invalid_calendar_dates_left_unchanged(self) -> None:
        for raw in (
            "31 February 1987",
            "February 29, 2023",
            "1987-02-31",
            "31/02/1987",
            "31-04-2020",
            "13/13/2020",
            "02-31-1987",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_date_literal(raw), raw)

    def test_month_year_bare_year_leading_zero_and_plain_text_preserved(self) -> None:
        for raw in (
            "August 1991",
            "august 1991",
            "1835",
            "1991",
            "0927",
            "01325",
            "0042",
            "Relativity",
            "Van Nuys' Los Angeles",
            "31 July 2016 (JD2457600.5)",
            "",
            "   ",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_date_literal(raw), raw)


class DatatypeValidationTests(unittest.TestCase):
    def test_date_datatype(self):
        self.assertTrue(
            _validate_datatype_literal(
                "1976-04-01",
                "http://www.w3.org/2001/XMLSchema#date",
            )
        )
        self.assertFalse(
            _validate_datatype_literal(
                "31 February 1987",
                "http://www.w3.org/2001/XMLSchema#date",
            )
        )

    def test_integer_datatypes(self):
        xsd = "http://www.w3.org/2001/XMLSchema#"

        self.assertTrue(_validate_datatype_literal("42", xsd + "integer"))
        self.assertFalse(_validate_datatype_literal("hello", xsd + "integer"))
        self.assertTrue(
            _validate_datatype_literal("0", xsd + "nonNegativeInteger")
        )
        self.assertFalse(
            _validate_datatype_literal("-1", xsd + "nonNegativeInteger")
        )
        self.assertTrue(
            _validate_datatype_literal("5", xsd + "positiveInteger")
        )
        self.assertFalse(
            _validate_datatype_literal("0", xsd + "positiveInteger")
        )

    def test_floating_point_datatypes(self):
        xsd = "http://www.w3.org/2001/XMLSchema#"

        self.assertTrue(_validate_datatype_literal("3.14", xsd + "double"))
        self.assertTrue(_validate_datatype_literal("-2.5", xsd + "float"))
        self.assertFalse(_validate_datatype_literal("abc", xsd + "double"))
        self.assertTrue(_validate_datatype_literal("INF", xsd + "double"))
        self.assertTrue(_validate_datatype_literal("NaN", xsd + "float"))

    def test_string_and_unsupported_datatypes(self):
        xsd = "http://www.w3.org/2001/XMLSchema#"

        self.assertTrue(
            _validate_datatype_literal("Hello world", xsd + "string")
        )
        self.assertIsNone(
            _validate_datatype_literal("anything", xsd + "someUnknownType")
        )
        self.assertIsNone(
            _validate_datatype_literal(
                "anything",
                "http://dbpedia.org/ontology/Person",
            )
        )


if __name__ == "__main__":
    unittest.main()
