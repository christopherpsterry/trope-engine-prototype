# Recommended Next Steps

## Done In This Prototype

- Search and inspection commands: `search-tropes`, `show-trope`, `related-tropes`, `top-tropes`.
- Representative example lookup: `examples` and the UI examples panel.
- Curated pack controls in `config/pack_curation.json`.
- Optional enrichment batch/apply workflow.
- Optional OpenAI-compatible LLM classification client.
- Local browser UI via `serve-ui`.
- UI lock/regenerate/save workflow.
- UI saved-pack loading.
- UI JSON pack import/export round trip.
- UI enrichment status and batch export.
- UI AI pack builder with local draft mode and optional structured LLM selection.
- Deterministic pack quality checks.
- Curated golden pack fixture coverage.
- Persistent representative-example SQLite index.
- MIT license for the source code.

## 1. Improve Pack Editing Further

Add UI support for:

- comparing multiple candidate packs side by side
- renaming packs before save
- editing per-trope `use_in_story` notes

## 2. Add Regression Checks For Pack Quality

The first deterministic checks and one golden fixture exist. Next, add fixture-based regression checks for:

- near-duplicate trope names
- mode-inappropriate tropes
- missing role coverage
- weak fantasy relevance

Keep a few more curated fixture packs as expected-quality examples.

## 3. Harden The LLM Client

The current client can call an OpenAI-compatible Responses API. Next, harden it with:

- retry/backoff
- resumable output
- batch cost estimates
- model/provider profiles
- fixture tests against mocked API responses
- explicit UI error states for missing API key, missing model, timeout, and provider errors

Keep LLM output as a separate enrichment file so the raw deterministic pipeline remains reproducible.

## 4. Extend Persistent Indexing

The representative examples index exists. If search or related-trope expansion becomes slow, add compact indexes for:

- normalized text tokens
- role/genre/flavor facets
- co-occurrence adjacency map
- curated/enriched effective tags

## 5. Add Evaluation Loops

Generate several packs per mode and score them for:

- role balance
- duplicate or near-duplicate tropes
- fantasy relevance
- prompt usefulness
- tonal coherence

Keep these checks deterministic first, then add optional LLM critique later.

## 6. Add Reddit As A Separate Signal Later

Do not make Reddit a primary data source. If added, keep it as an optional enrichment module:

- trope or phrase mention counts
- post scores
- comment-derived "why people like it" summaries
- recency signals

This preserves the clean TV Tropes backbone while adding zeitgeist information.
