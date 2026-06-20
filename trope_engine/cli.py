from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analytics import compute_analytics
from .enrichment import apply_enrichment, export_enrichment_batch
from .examples import build_examples_index, find_examples
from .generate import MODE_LABELS, generate_pack_files
from .llm import classify_enrichment_requests
from .normalize import normalize_dataset
from .quality import evaluate_pack
from .schema import inspect_dataset
from .search import (
    load_trope_stats,
    record_as_json,
    related_tropes,
    resolve_trope,
    search_tropes,
    summarize_record,
    top_tropes,
)
from .utils import resolve_raw_dir
from .web import run_server

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "TVTropesData" / "TVTropesData"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_DOCS_DIR = PROJECT_ROOT / "docs"
DEFAULT_ENRICHMENT_DIR = PROJECT_ROOT / "data" / "enrichment"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trope-engine",
        description="Offline trope knowledge engine prototype for the dhruvilgala/tvtropes dataset.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect local CSV schema and write documentation.")
    inspect_parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    inspect_parser.add_argument("--markdown", type=Path, default=DEFAULT_DOCS_DIR / "dataset_schema.md")
    inspect_parser.add_argument("--json", type=Path, default=DEFAULT_PROCESSED_DIR / "schema_summary.json")
    inspect_parser.add_argument(
        "--sample-rows",
        type=int,
        default=0,
        help="Optional number of sample rows to include in generated schema docs.",
    )
    inspect_parser.set_defaults(func=cmd_inspect)

    normalize_parser = subparsers.add_parser("normalize", help="Normalize raw CSV records into JSONL.")
    normalize_parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    normalize_parser.add_argument("--out-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    normalize_parser.add_argument("--limit", type=int, default=None, help="Optional total example-row limit for smoke tests.")
    normalize_parser.add_argument("--limit-per-media", type=int, default=None, help="Optional per-media example-row limit.")
    normalize_parser.set_defaults(func=cmd_normalize)

    analytics_parser = subparsers.add_parser("analytics", help="Compute frequency, co-occurrence, and enriched trope tags.")
    analytics_parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    analytics_parser.add_argument("--top-pairs", type=int, default=10000)
    analytics_parser.add_argument("--max-tropes-per-work", type=int, default=40)
    analytics_parser.set_defaults(func=cmd_analytics)

    index_parser = subparsers.add_parser("build-index", help="Build local SQLite indexes for faster UI/example lookups.")
    index_parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    index_parser.add_argument("--out", type=Path, default=None)
    index_parser.add_argument("--max-examples-per-trope", type=int, default=8)
    index_parser.add_argument("--max-examples-per-media", type=int, default=3)
    index_parser.add_argument("--text-limit", type=int, default=700)
    index_parser.set_defaults(func=cmd_build_index)

    search_parser = subparsers.add_parser("search-tropes", help="Search trope stats by text and heuristic filters.")
    add_processed_arg(search_parser)
    add_enrichment_arg(search_parser)
    search_parser.add_argument("query", nargs="?", default="")
    add_filter_args(search_parser)
    search_parser.add_argument("--limit", type=int, default=20)
    search_parser.add_argument("--json", action="store_true", help="Write JSON instead of a compact table.")
    search_parser.set_defaults(func=cmd_search_tropes)

    show_parser = subparsers.add_parser("show-trope", help="Show one trope by id, slug, or name.")
    add_processed_arg(show_parser)
    add_enrichment_arg(show_parser)
    show_parser.add_argument("trope")
    show_parser.add_argument("--json", action="store_true", help="Write JSON instead of a compact detail view.")
    show_parser.set_defaults(func=cmd_show_trope)

    related_parser = subparsers.add_parser("related-tropes", help="Show tropes that co-occur with a trope.")
    add_processed_arg(related_parser)
    add_enrichment_arg(related_parser)
    related_parser.add_argument("trope")
    related_parser.add_argument("--limit", type=int, default=20)
    related_parser.add_argument("--json", action="store_true", help="Write JSON instead of a compact table.")
    related_parser.set_defaults(func=cmd_related_tropes)

    examples_parser = subparsers.add_parser("examples", help="Show representative normalized examples for a trope.")
    add_processed_arg(examples_parser)
    add_enrichment_arg(examples_parser)
    examples_parser.add_argument("trope")
    examples_parser.add_argument("--media", choices=["literature", "film", "television"], default=None)
    examples_parser.add_argument("--limit", type=int, default=8)
    examples_parser.add_argument("--json", action="store_true")
    examples_parser.set_defaults(func=cmd_examples)

    top_parser = subparsers.add_parser("top-tropes", help="List top tropes by examples, works, popularity, parody, or inversion.")
    add_processed_arg(top_parser)
    add_enrichment_arg(top_parser)
    add_filter_args(top_parser)
    top_parser.add_argument("--sort", choices=["examples", "works", "popularity", "parody", "inversion"], default="examples")
    top_parser.add_argument("--limit", type=int, default=20)
    top_parser.add_argument("--json", action="store_true", help="Write JSON instead of a compact table.")
    top_parser.set_defaults(func=cmd_top_tropes)

    export_parser = subparsers.add_parser("export-enrichment-batch", help="Export JSONL requests for optional LLM trope classification.")
    add_processed_arg(export_parser)
    export_parser.add_argument("--out", type=Path, default=DEFAULT_ENRICHMENT_DIR / "trope_enrichment_requests.jsonl")
    export_parser.add_argument("--query", default="")
    export_parser.add_argument("--role", default=None)
    export_parser.add_argument("--genre", default=None)
    export_parser.add_argument("--min-examples", type=int, default=25)
    export_parser.add_argument("--limit", type=int, default=100)
    export_parser.set_defaults(func=cmd_export_enrichment_batch)

    apply_parser = subparsers.add_parser("apply-enrichment", help="Validate and normalize returned LLM enrichment JSONL.")
    apply_parser.add_argument("input", type=Path)
    apply_parser.add_argument("--out", type=Path, default=DEFAULT_PROCESSED_DIR / "trope_enrichment.jsonl")
    apply_parser.set_defaults(func=cmd_apply_enrichment)

    classify_parser = subparsers.add_parser("classify-enrichment", help="Call an OpenAI-compatible Responses API for enrichment requests.")
    classify_parser.add_argument("input", type=Path)
    classify_parser.add_argument("--out", type=Path, default=DEFAULT_PROCESSED_DIR / "trope_enrichment.jsonl")
    classify_parser.add_argument("--model", default=None, help="Model to use. Defaults to OPENAI_MODEL.")
    classify_parser.add_argument("--api-url", default="https://api.openai.com/v1/responses")
    classify_parser.add_argument("--limit", type=int, default=None)
    classify_parser.add_argument("--request-delay", type=float, default=0.0)
    classify_parser.add_argument("--timeout", type=int, default=90)
    classify_parser.set_defaults(func=cmd_classify_enrichment)

    check_parser = subparsers.add_parser("check-pack", help="Run deterministic quality checks for a pack JSON file.")
    check_parser.add_argument("pack", type=Path)
    check_parser.add_argument("--mode", default=None)
    check_parser.add_argument("--json", action="store_true")
    check_parser.set_defaults(func=cmd_check_pack)

    serve_parser = subparsers.add_parser("serve-ui", help="Serve the local browser UI for searching tropes and editing packs.")
    add_processed_arg(serve_parser)
    add_enrichment_arg(serve_parser)
    serve_parser.add_argument("--curation", type=Path, default=None, help="Optional pack curation JSON config.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.set_defaults(func=cmd_serve_ui)

    generate_parser = subparsers.add_parser("generate-pack", help="Generate a JSON and Markdown trope pack.")
    generate_parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    add_enrichment_arg(generate_parser)
    generate_parser.add_argument("--curation", type=Path, default=None, help="Optional pack curation JSON config.")
    generate_parser.add_argument("--mode", choices=sorted(MODE_LABELS), required=True)
    generate_parser.add_argument("--count", type=int, default=16)
    generate_parser.add_argument("--seed", type=int, default=7)
    generate_parser.add_argument("--out-json", type=Path, default=None)
    generate_parser.add_argument("--out-markdown", type=Path, default=None)
    generate_parser.set_defaults(func=cmd_generate_pack)

    build = subparsers.add_parser("build", help="Run inspect, normalize, analytics, and all pack generators.")
    build.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    build.add_argument("--out-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    build.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    build.add_argument("--limit", type=int, default=None, help="Optional total example-row limit for smoke tests.")
    build.add_argument("--limit-per-media", type=int, default=None, help="Optional per-media example-row limit.")
    build.add_argument("--top-pairs", type=int, default=10000)
    build.add_argument("--max-tropes-per-work", type=int, default=40)
    build.add_argument("--skip-example-index", action="store_true", help="Skip the local examples SQLite index.")
    build.add_argument("--index-max-examples-per-trope", type=int, default=8)
    build.add_argument("--index-max-examples-per-media", type=int, default=3)
    build.add_argument("--index-text-limit", type=int, default=700)
    build.add_argument("--pack-count", type=int, default=16)
    build.add_argument("--seed", type=int, default=7)
    build.add_argument("--curation", type=Path, default=None, help="Optional pack curation JSON config.")
    build.add_argument("--enrichment", type=Path, default=None, help="Optional trope enrichment JSONL to merge for pack generation.")
    build.set_defaults(func=cmd_build)
    return parser


def add_processed_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)


def add_enrichment_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--enrichment", type=Path, default=None, help="Optional trope enrichment JSONL to merge at read time.")


def add_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--role", default=None, help="Filter by narrative role, e.g. reveal or worldbuilding.")
    parser.add_argument("--genre", default=None, help="Filter by genre fit, e.g. fantasy.")
    parser.add_argument("--flavor", default=None, help="Filter by emotional flavor, e.g. tragic.")
    parser.add_argument("--risk", choices=["low", "medium", "high"], default=None, help="Filter by overuse risk.")
    parser.add_argument("--min-examples", type=int, default=0)


def cmd_inspect(args: argparse.Namespace) -> int:
    payload = inspect_dataset(
        args.raw_dir,
        markdown_path=args.markdown,
        json_path=args.json,
        sample_rows=args.sample_rows,
    )
    print(f"Inspected {len(payload['tables'])} CSV tables from {payload['raw_dir']}")
    print(f"Wrote {args.markdown}")
    print(f"Wrote {args.json}")
    return 0


def cmd_normalize(args: argparse.Namespace) -> int:
    summary = normalize_dataset(
        args.raw_dir,
        args.out_dir,
        limit_examples=args.limit,
        limit_per_media=args.limit_per_media,
    )
    print(f"Normalized {summary['tropes']:,} tropes, {summary['examples']:,} examples, {summary['works']:,} works")
    print(f"Wrote outputs under {summary['out_dir']}")
    return 0


def cmd_analytics(args: argparse.Namespace) -> int:
    summary = compute_analytics(
        args.processed_dir,
        top_pairs=args.top_pairs,
        max_tropes_per_work=args.max_tropes_per_work,
    )
    print(f"Computed stats for {summary['trope_stats']:,} tropes")
    print(f"Wrote {summary['cooccurrence_pairs']:,} co-occurrence pairs")
    return 0


def cmd_build_index(args: argparse.Namespace) -> int:
    summary = build_examples_index(
        args.processed_dir,
        out_path=args.out,
        max_examples_per_trope=args.max_examples_per_trope,
        max_examples_per_media=args.max_examples_per_media,
        text_limit=args.text_limit,
    )
    print(f"Indexed {summary['indexed_rows']:,} examples for {summary['indexed_tropes']:,} tropes")
    print(f"Wrote {summary['output']}")
    return 0


def cmd_search_tropes(args: argparse.Namespace) -> int:
    records = load_trope_stats(args.processed_dir, enrichment_path=args.enrichment)
    results = search_tropes(
        records,
        query=args.query,
        role=args.role,
        genre=args.genre,
        flavor=args.flavor,
        risk=args.risk,
        min_examples=args.min_examples,
        limit=args.limit,
    )
    print_json_or_table(results, as_json=args.json)
    return 0


def cmd_show_trope(args: argparse.Namespace) -> int:
    records = load_trope_stats(args.processed_dir, enrichment_path=args.enrichment)
    record = summarize_record(resolve_trope(records, args.trope), full_description=True)
    if args.json:
        print(record_as_json(record))
    else:
        print_trope_detail(record)
    return 0


def cmd_related_tropes(args: argparse.Namespace) -> int:
    records = load_trope_stats(args.processed_dir, enrichment_path=args.enrichment)
    result = related_tropes(records, args.trope, limit=args.limit)
    if args.json:
        print(record_as_json(result))
    else:
        print_trope_detail(result["trope"])
        print()
        print_table(result["related"])
    return 0


def cmd_examples(args: argparse.Namespace) -> int:
    records = load_trope_stats(args.processed_dir, enrichment_path=args.enrichment)
    result = find_examples(
        args.processed_dir,
        args.trope,
        records=records,
        media=args.media,
        limit=args.limit,
    )
    if args.json:
        print(record_as_json(result))
    else:
        print(f"{result['name']} ({result['trope_id']})")
        for example in result["examples"]:
            print()
            print(f"{example['work_title']} [{example['media']}]")
            print(example["example_text"])
    return 0


def cmd_top_tropes(args: argparse.Namespace) -> int:
    records = load_trope_stats(args.processed_dir, enrichment_path=args.enrichment)
    results = top_tropes(
        records,
        role=args.role,
        genre=args.genre,
        flavor=args.flavor,
        risk=args.risk,
        min_examples=args.min_examples,
        sort=args.sort,
        limit=args.limit,
    )
    print_json_or_table(results, as_json=args.json)
    return 0


def cmd_export_enrichment_batch(args: argparse.Namespace) -> int:
    summary = export_enrichment_batch(
        args.processed_dir,
        out_path=args.out,
        query=args.query,
        role=args.role,
        genre=args.genre,
        min_examples=args.min_examples,
        limit=args.limit,
    )
    print(f"Exported {summary['requests']:,} enrichment requests")
    print(f"Wrote {summary['output']}")
    return 0


def cmd_apply_enrichment(args: argparse.Namespace) -> int:
    summary = apply_enrichment(args.input, out_path=args.out)
    print(f"Applied enrichment for {summary['enriched_tropes']:,} tropes")
    print(f"Wrote {summary['output']}")
    return 0


def cmd_classify_enrichment(args: argparse.Namespace) -> int:
    summary = classify_enrichment_requests(
        args.input,
        out_path=args.out,
        model=args.model,
        api_url=args.api_url,
        limit=args.limit,
        request_delay=args.request_delay,
        timeout=args.timeout,
    )
    print(f"Classified {summary['classified']:,} enrichment requests")
    print(f"Wrote {summary['output']}")
    return 0


def cmd_check_pack(args: argparse.Namespace) -> int:
    payload = json.loads(args.pack.read_text(encoding="utf-8"))
    quality = evaluate_pack(payload, mode=args.mode)
    if args.json:
        print(record_as_json(quality))
    else:
        print(f"Quality score: {quality['score']}")
        for check in quality["checks"]:
            print(f"[{check['severity']}] {check['code']}: {check['message']}")
    return 0


def cmd_serve_ui(args: argparse.Namespace) -> int:
    run_server(
        processed_dir=args.processed_dir,
        host=args.host,
        port=args.port,
        curation_path=args.curation,
        enrichment_path=args.enrichment,
    )
    return 0


def cmd_generate_pack(args: argparse.Namespace) -> int:
    pack = generate_pack_files(
        args.processed_dir,
        mode=args.mode,
        count=args.count,
        seed=args.seed,
        out_json=args.out_json,
        out_markdown=args.out_markdown,
        curation_path=args.curation,
        enrichment_path=args.enrichment,
    )
    print(f"Generated {pack['label']} with {pack['trope_count']} tropes")
    print(f"Wrote {pack['outputs']['json']}")
    print(f"Wrote {pack['outputs']['markdown']}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    raw_dir = resolve_raw_dir(args.raw_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.docs_dir.mkdir(parents=True, exist_ok=True)

    schema = inspect_dataset(
        raw_dir,
        markdown_path=args.docs_dir / "dataset_schema.md",
        json_path=args.out_dir / "schema_summary.json",
    )
    print(f"Inspected {len(schema['tables'])} CSV tables")

    normalization = normalize_dataset(
        raw_dir,
        args.out_dir,
        limit_examples=args.limit,
        limit_per_media=args.limit_per_media,
    )
    print(f"Normalized {normalization['examples']:,} examples")

    analytics = compute_analytics(
        args.out_dir,
        top_pairs=args.top_pairs,
        max_tropes_per_work=args.max_tropes_per_work,
    )
    print(f"Computed {analytics['cooccurrence_pairs']:,} co-occurrence pairs")

    if not args.skip_example_index:
        index = build_examples_index(
            args.out_dir,
            max_examples_per_trope=args.index_max_examples_per_trope,
            max_examples_per_media=args.index_max_examples_per_media,
            text_limit=args.index_text_limit,
        )
        print(f"Indexed {index['indexed_rows']:,} examples")

    for mode in ["serious", "parody", "anti"]:
        pack = generate_pack_files(
            args.out_dir,
            mode=mode,
            count=args.pack_count,
            seed=args.seed,
            curation_path=args.curation,
            enrichment_path=args.enrichment,
        )
        print(f"Generated {pack['label']}: {pack['outputs']['markdown']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


def print_json_or_table(records: list[dict[str, object]], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(records, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print_table(records)


def print_table(records: list[dict[str, object]]) -> None:
    if not records:
        print("No matching tropes.")
        return
    headers = ["trope_id", "name", "examples", "roles", "genres", "risk"]
    widths = [9, 34, 8, 22, 22, 6]
    print("  ".join(header.ljust(width) for header, width in zip(headers, widths, strict=True)))
    print("  ".join("-" * width for width in widths))
    for record in records:
        row = [
            str(record.get("trope_id", ""))[: widths[0]],
            str(record.get("name", ""))[: widths[1]],
            str(record.get("example_count", ""))[: widths[2]],
            ", ".join(_string_values(record.get("narrative_roles")))[: widths[3]],
            ", ".join(_string_values(record.get("genre_fit")))[: widths[4]],
            str(record.get("overuse_risk", ""))[: widths[5]],
        ]
        print("  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)))


def print_trope_detail(record: dict[str, object]) -> None:
    print(f"{record.get('name')} ({record.get('trope_id')})")
    print(f"Examples: {record.get('example_count')} | Works: {record.get('work_count')}")
    print(f"Roles: {', '.join(_string_values(record.get('narrative_roles')))}")
    print(f"Genres: {', '.join(_string_values(record.get('genre_fit')))}")
    print(f"Flavors: {', '.join(_string_values(record.get('emotional_flavors')))}")
    print(
        f"Risk: {record.get('overuse_risk')} | "
        f"Parody: {record.get('parody_potential')} | "
        f"Inversion: {record.get('inversion_potential')}"
    )
    print()
    print(record.get("description") or "")


def _string_values(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]
