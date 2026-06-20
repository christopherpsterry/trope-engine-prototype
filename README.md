# Trope Engine Prototype

Offline Python prototype for turning the locally downloaded `dhruvilgala/tvtropes` CSV dataset into structured trope data, simple analytics, and fantasy author-note/lore packs.

The prototype does not scrape TVTropes, Reddit, or any live site. It uses the local files under `TVTropesData/TVTropesData`.

## What It Builds

- `docs/dataset_schema.md`: generated schema notes and CSV row counts.
- `data/processed/tropes.jsonl`: normalized trope records with descriptions and first-pass heuristic tags.
- `data/processed/works.jsonl`: normalized work/title records with observed trope IDs.
- `data/processed/examples.jsonl`: normalized trope occurrence records across literature, film, and television.
- `data/processed/trope_stats.jsonl`: frequency, media counts, work coverage, co-occurrence neighbors, and enriched heuristic tags.
- `data/processed/cooccurrence.jsonl`: top trope pairs that occur in the same work.
- `data/processed/index/examples.sqlite3`: local representative-example index for fast detail views.
- `data/processed/packs/*.json` and `*.md`: generated trope packs for serious, parody, and anti-trope fantasy modes.
- a local browser UI for searching, inspecting, and editing trope packs.

## Repository Layout

```text
trope_engine/        Python package and CLI implementation
config/              Pack curation defaults
tests/               Unit tests
docs/                Generated schema docs plus architecture and roadmap notes
data/                Local generated data; ignored except for data/.gitkeep
TVTropesData/        Local extracted dataset; ignored
tvtropes/            Local copy of upstream research repo; ignored
```

See `docs/architecture.md` for module boundaries and extension points. See `docs/roadmap.md` for recommended next product and engineering work.

The source code is MIT licensed. The ignored local TV Tropes-derived dataset is not included in this repository and remains governed by its own source terms.

## Requirements

Python 3.10 or newer. No third-party Python packages are required.

Optional development tools are declared in `pyproject.toml`:

```powershell
python -m pip install -e ".[dev]"
```

## Common Commands

Inspect the downloaded CSVs and write schema docs:

```powershell
python -m trope_engine inspect
```

Committed schema docs omit raw sample values. For local debugging, write sampled docs to an ignored or scratch path:

```powershell
python -m trope_engine inspect --sample-rows 1 --markdown docs/local_dataset_schema.md
```

Normalize the full dataset:

```powershell
python -m trope_engine normalize
```

Compute frequency, co-occurrence, and enriched heuristic tags:

```powershell
python -m trope_engine analytics
```

Build the local example index used by the UI detail panel:

```powershell
python -m trope_engine build-index
```

Generate one pack:

```powershell
python -m trope_engine generate-pack --mode serious
python -m trope_engine generate-pack --mode parody
python -m trope_engine generate-pack --mode anti
```

Search and inspect the corpus:

```powershell
python -m trope_engine search-tropes prophecy --genre fantasy --limit 10
python -m trope_engine show-trope ChosenOne
python -m trope_engine related-tropes ChosenOne
python -m trope_engine examples ChosenOne --limit 5
python -m trope_engine top-tropes --genre fantasy --sort inversion --limit 20
```

Export optional LLM enrichment requests and apply returned tags:

```powershell
python -m trope_engine export-enrichment-batch --genre fantasy --limit 100
python -m trope_engine apply-enrichment data/enrichment/returned_tags.jsonl
```

Call an OpenAI-compatible Responses API to classify exported enrichment requests:

```powershell
$env:OPENAI_API_KEY = "..."
python -m trope_engine classify-enrichment data/enrichment/trope_enrichment_requests.jsonl --model YOUR_MODEL_ID
```

The classifier uses structured JSON output and writes `data/processed/trope_enrichment.jsonl`. You can pass that file back into search, generation, or the UI with `--enrichment`.

The request format targets the OpenAI Responses API structured-output shape documented at [Structured model outputs](https://developers.openai.com/api/docs/guides/structured-outputs).

The UI exposes enrichment status and can export `data/enrichment/ui_enrichment_requests.jsonl` from the current filters. The actual API call stays in the CLI so API keys are not handled by browser code.

The UI also includes an AI pack builder. `Draft` builds a local no-key pack from the brief, search signals, and role balance. `AI Build` sends a bounded shortlist of local trope candidates plus the brief to an OpenAI-compatible Responses API and expects structured JSON containing selected trope IDs, roles, rationale, and `use_in_story` notes. Set the API key on the server process, not in browser storage:

```powershell
$env:OPENAI_API_KEY = "..."
$env:OPENAI_MODEL = "YOUR_MODEL_ID"
python -m trope_engine serve-ui --port 8765
```

You can also type a model name in the UI. The API key is still read server-side from `OPENAI_API_KEY`.

Check pack quality:

```powershell
python -m trope_engine check-pack data/processed/packs/serious_pack.json
```

Serve the local UI:

```powershell
python -m trope_engine serve-ui --port 8765
```

Then open `http://127.0.0.1:8765`.

CLI defaults resolve local data paths from this repository checkout, so the command can be run from another PowerShell directory. Pass `--processed-dir` when using a different processed dataset.

Run the whole pipeline:

```powershell
python -m trope_engine build
```

Run a small smoke build:

```powershell
python -m trope_engine build --limit-per-media 25 --out-dir data/smoke --docs-dir docs/smoke --top-pairs 200 --max-tropes-per-work 20 --pack-count 8
```

Run tests:

```powershell
python -m unittest discover -s tests
```

Run linting if dev dependencies are installed:

```powershell
ruff check .
mypy
```

## Current Full Build

The current full build processed:

- 30,984 tropes
- 1,919,844 trope examples
- 40,435 works
- 10,000 top co-occurrence pairs

The normalized occurrence file is intentionally large because it preserves local example text for downstream prompt experiments.

Raw data and generated outputs are ignored by git. Commit the source code, tests, docs, and configuration; regenerate `data/processed` locally when needed.

## Heuristic Tags

The prototype tags tropes with:

- narrative roles: character, relationship, plot, worldbuilding, theme, scene, reveal, ending
- genre fit, with fantasy as the main target
- emotional flavors
- overuse risk
- parody potential
- inversion potential
- popularity score from observed example frequency

These tags are deterministic keyword heuristics, not LLM judgments. They are useful for building a first searchable corpus and pack generator, but they should be treated as editable signals.

## Pack Generation

The pack generator selects literature-backed trope candidates and balances them across story roles. Serious and anti-trope modes use stricter fantasy/mythic display-name filters; parody mode allows broader high-risk and absurd tropes.

Pack curation lives in `config/pack_curation.json`. It can exclude terms, prefer terms, and force include or exclude specific trope IDs without changing Python code.

The UI can lock specific tropes, regenerate only unlocked slots, save edited packs to `data/processed/packs/custom`, load saved packs, import/export pack JSON, export Markdown, show quality checks, draft or AI-build packs from a general story brief, export LLM enrichment batches, and show representative examples for the selected trope.

Use JSON as the round-trip project format: export it for backup, versioning, or handoff, then import it later to keep editing. Use Markdown as the compact handoff format for an AI writing tool or drafting app.

Each pack contains:

- an author note
- a lore prompt
- outline constraints
- selected tropes grouped by story role
- JSON fields suitable for passing into another writing system

## Next Useful Steps

- Add retry/backoff and resumable writes to the LLM classifier.
- Add per-trope `use_in_story` editing in the UI.
- Add model/provider profiles and cost estimates for AI Build.
- Add Reddit or r/TopCharacterTropes as a separate popularity-signal module later, without making it the primary dataset.
- Add more indexes if search facets or co-occurrence expansion become slow on larger derived datasets.
