# Architecture

This project is an offline pipeline around the locally downloaded `dhruvilgala/tvtropes` CSV dataset. It intentionally keeps raw data, generated outputs, and source code separated so the repository can stay small and reproducible.

## Data Flow

```text
TVTropesData/TVTropesData/*.csv
-> inspect
-> normalize
-> analytics
-> build-index
-> generate-pack
```

## Modules

- `trope_engine.cli`: argparse command surface.
- `trope_engine.schema`: CSV schema inspection and generated dataset documentation.
- `trope_engine.normalize`: raw CSV streaming and normalized JSONL writers.
- `trope_engine.analytics`: trope frequency, work coverage, media counts, and co-occurrence.
- `trope_engine.tagging`: deterministic heuristic tags for narrative role, genre fit, emotional flavor, overuse risk, parody potential, and inversion potential.
- `trope_engine.search`: reusable search, top-list, detail, and related-trope functions.
- `trope_engine.ai_assistant`: local candidate shortlist construction and optional structured LLM pack-building.
- `trope_engine.curation`: pack include/exclude/preference config handling.
- `trope_engine.enrichment`: offline LLM classification batch export and returned-tag normalization.
- `trope_engine.llm`: optional OpenAI-compatible Responses API client for structured enrichment classification.
- `trope_engine.examples`: SQLite example-index generation plus fallback streaming lookup from normalized occurrence records.
- `trope_engine.packs`: saved-pack listing and safe local pack loading helpers.
- `trope_engine.quality`: deterministic pack quality checks.
- `trope_engine.generate`: pack selection and JSON/Markdown author-note output.
- `trope_engine.web`: local HTTP server and JSON API for the browser UI, including pack import normalization.
- `trope_engine.utils`: shared filesystem, CSV, JSONL, and text helpers.

## Repository Boundaries

The following are local-only and should not be committed:

- `TVTropesData.zip`
- `TVTropesData/`
- `tvtropes/`
- `data/processed/`
- `data/enrichment/`

The committed project should contain code, tests, docs, and small fixtures only. Large derived files can be regenerated with `python -m trope_engine build`.

## Extension Points

- Add richer classifiers behind `trope_engine.tagging` without changing normalized data shape.
- Add new signal sources, such as Reddit popularity, as separate modules that enrich `trope_stats.jsonl`.
- Add curated include/exclude lists for pack generation before changing selection code.

## Engineering Notes

- The pipeline streams raw CSV rows to avoid loading the 1.9M occurrence table into memory during normalization.
- Co-occurrence computation caps very dense works with `--max-tropes-per-work` to keep pair counts tractable.
- The example index stores only representative examples per trope, keeping UI detail lookup fast without committing generated data.
- The current pack generator is deterministic for a given seed.
- The browser UI is local-only and reads from the same processed JSONL files as the CLI.
- Optional LLM output is stored as a separate enrichment JSONL and merged at read time.
- Edited packs are saved under ignored local output paths, not committed source paths.
- Pack JSON is the round-trip editing format; Markdown is the compact downstream writing-tool handoff.
- The UI can export LLM enrichment request batches, but API-key classification stays in the CLI boundary.
- The UI AI pack builder reads `OPENAI_API_KEY` server-side and sends the model only bounded local candidate summaries, not the full corpus.
- Heuristic tags are useful first-pass signals, not editorial truth.
