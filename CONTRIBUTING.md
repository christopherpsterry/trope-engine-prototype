# Contributing

## Local Setup

```powershell
python -m pip install -e .
python -B -m unittest discover -s tests
python -B -m trope_engine --help
python -B -m trope_engine check-pack data/processed/packs/serious_pack.json
```

Optional development tools:

```powershell
python -m pip install -e ".[dev]"
ruff check .
mypy
```

## Data Policy

Do not commit raw or generated dataset files. The repository ignores:

- `TVTropesData.zip`
- `TVTropesData/`
- `tvtropes/`
- `data/processed/`
- `data/enrichment/`

Generated outputs should be reproduced locally with:

```powershell
python -m trope_engine build
```

Local UI checks can be run with:

```powershell
python -m trope_engine serve-ui --port 8765
```

## Change Guidelines

- Keep deterministic pipeline stages separate: inspect, normalize, analytics, generate.
- Prefer adding tests around text normalization, tagging rules, and pack selection behavior.
- Treat heuristic tags as signals, not ground truth.
- Add new data sources as optional enrichment modules rather than changing the core TV Tropes loader.
- Keep LLM or Reddit-derived labels in separate enrichment files and merge them at read time.
- Keep API keys in the server environment; do not commit them or persist them in browser storage.
- Keep saved UI packs under ignored local data paths unless they are intentionally promoted to small fixtures.
- Keep committed fixtures small, deterministic, and free of raw dataset excerpts.
- Keep committed dataset docs schema-only by default. If you generate sample rows, write them to a local scratch path.
