# Reproducibility Bundle — final benchmark run

Everything needed to regenerate the reported Text2KGBench (dbpedia_webnlg) numbers.

## Code
- **Frozen code:** tag [`v14-final`](https://github.com/NakulSingh156/dbpedia-neuro-symbolic-extraction/tree/v14-final) (commit [`340d5755c4547cbf77ce650e0e538c8953e7eafe`](https://github.com/NakulSingh156/dbpedia-neuro-symbolic-extraction/commit/340d5755c4547cbf77ce650e0e538c8953e7eafe)) in the original [dbpedia-neuro-symbolic-extraction](https://github.com/NakulSingh156/dbpedia-neuro-symbolic-extraction) repository — the frozen pipeline version, files at the repository root; all 19 final domain scores come from this exact code. The tag is the canonical reference: commit hashes in that repository changed when its history was cleaned of an oversized file, so older references (such as `bf6bad0`) do not resolve.
- **Snapshot in this repository:** `GSoC26/src/` holds the v14-final pipeline as merged in [PR #59](https://github.com/dbpedia/neural-extraction-framework/pull/59) (commit [`bee97d8`](https://github.com/dbpedia/neural-extraction-framework/commit/bee97d8a168460e1e868aeb6d8421ec6d7270f7c)), with deployment-only changes on top of the frozen tree: `REDIS_HOST`, `REDIS_PORT`, `DBPEDIA_SPARQL_ENDPOINT`, `TARGET_MODEL`, and `OPENROUTER_BASE_URL` are read from environment variables, and the API-key prompt is skipped when stdin is not a TTY. The defaults match the frozen v14-final source tree, not the benchmark run: `DBPEDIA_SPARQL_ENDPOINT` defaults to `https://dbpedia.org/sparql` and `TARGET_MODEL` defaults to `meta-llama/llama-3.3-70b-instruct`, so both require overrides to the as-run values (`http://localhost:7878/query` and `openai/gpt-5.6-luna`; see Configuration and the run command below) to reproduce the reported numbers. `chunked_runner.py`, `text2kg_harness.py`, `per_sentence_timeout.py`, and `repair_tiers.py` are byte-identical to v14-final.
- **Entry point:** `src/chunked_runner.py` → `chunked_domain(<slug>)`; pipeline in `src/autonomous_pipeline_v13.py` (v14 patches included, see `CHANGES.md`).
- **Prompts:** embedded in `src/autonomous_pipeline_v13.py` (Node 0 pre-processor, Node 1 extractor, Judge).

## Model
- **LLM:** `openai/gpt-5.6-luna` via OpenRouter (`https://openrouter.ai/api/v1`), temperature 0, max_retries 1.
- Set `OPENROUTER_API_KEY` in the environment. No fine-tuning anywhere; the LLM is the only non-local, paid component.

## Benchmark
- **Text2KGBench** dbpedia_webnlg split: 19 domains, 2,014 test sentences, official exact-triple metric (per-sentence F1, macro-averaged per domain).
- Local path expected: `~/Text2KGBench/data/dbpedia_webnlg` (train + test + per-domain ontologies).
- **Version:** commit `50a3d255371b8817cdff70fd88459ac82b339cfe` (2024-05-05) of the Text2KGBench repository.
- Train split is used only for learned conventions (quoting, predicate aliases, value formats, few-shot retrieval) — never for weights.

## Local surface-form index (Redis, port 6380)
- 16.2M mention entries built offline from DBpedia dump files (labels, redirects, anchor texts) by `build_index.py`; popularity scores by `build_popularity.py`; import/export via `import_index.py` / `export_index.py`.
- **Dump sources:** DBpedia Databus `generic` artifacts `labels`, `redirects`,
  `disambiguations` (lang=en), resolved to the latest release at build time by
  `download_dumps.py` via the Databus SPARQL endpoint (the script logs the
  resolved version URLs when run).

## Local SPARQL store (oxigraph, port 7878)
- Local DBpedia triple load served at `http://localhost:7878/query`; configured via `pl.DBPEDIA_SPARQL_ENDPOINT`.
- **Loaded dumps** (bulk load completed 2026-06-27; store 18 GB at load,
  15 GB after `optimize.sh` compaction): `dbpedia_text2sparql_ontology.nt`,
  `instance_types_en.ttl`, `instance_types_transitive_en.ttl`,
  `persondata_en.ttl`, `labels_en.ttl`, `short_abstracts_en.ttl`,
  `mappingbased_literals_en.ttl`, `mappingbased_objects_en.ttl`,
  `infobox_properties_en.ttl` (English DBpedia; load script `load.sh` and full
  `load.log` retained on the build host).

## Ontology snapshot
- `data/dbpedia.owl` snapshot in repo — affects predicate linking, the datatype short-circuit, and gate range rules.

## Configuration (as run)
```python
os.environ["USE_TF"] = "0"
pl.TARGET_MODEL = "openai/gpt-5.6-luna"
pl.USE_LOCAL_INDEX = True
pl.DBPEDIA_SPARQL_ENDPOINT = "http://localhost:7878/query"
# In-code flags at v14-final defaults: TIER16_RANGE_SWAP=False,
# ENFORCE_ENTITY_LOCK=True, FAITHFUL_EXTRACTION_MODE=True.
```

## Run command
Run from `GSoC26/` (the directory that contains `src/` and `data/`). The pipeline
reads `dbpedia.owl` from the working directory at import time, so the import runs
from `data/` and returns to `GSoC26/` before the runner starts:

```python
import os, sys
os.environ["USE_TF"] = "0"
sys.path.insert(0, os.path.abspath("src"))    # imports: autonomous_pipeline_v13, text2kg_harness
os.chdir("data")                              # dbpedia.owl is loaded from the cwd at import
import autonomous_pipeline_v13 as pl
os.chdir("..")                                # back to GSoC26/ so results_<slug>.json are saved here

pl.TARGET_MODEL = "openai/gpt-5.6-luna"
pl.USE_LOCAL_INDEX = True
pl.DBPEDIA_SPARQL_ENDPOINT = "http://localhost:7878/query"

ns = {"extract_all_triples": pl.extract_all_triples}
exec(open("src/chunked_runner.py").read(), ns)
P, R, F, rows = ns["chunked_domain"]("13_food")   # per domain; results_<slug>.json saved incrementally
```

## Determinism notes
- Temperature 0; index, ranking, gate, and formatting are fully deterministic.
- Residual variance source: OpenRouter may route between providers of the same model. Measured reproducibility: 10_comicscharacter full re-run (Mac vs server) differed by 0.001 F1.

## Fix scope (Ara's question 3)
| Fix (v14) | Code path | Scope |
|---|---|---|
| Per-domain literal flags (leak fix) | Node 3 datatype short-circuit | Generic mechanism; behavior learned per-domain from train (by design) |
| Context-qualified sense lookup + qualifier bonus | Node 2 candidate fetch, Node 3 ranking | Generic — driven by sentence words only |
| Index cross-check before literal demotion | SPARQL gate | Generic |
| Symmetric-predicate swap guard | SPARQL gate | Generic (fixed predicate list from DBpedia semantics) |
| Year/currency literal polish | Emitter | Generic |

No fix references any benchmark domain by name.
