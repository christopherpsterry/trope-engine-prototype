from __future__ import annotations

import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .ai_assistant import ai_assistant_status, build_ai_pack
from .curation import load_curation
from .enrichment import export_enrichment_batch
from .examples import examples_index_metadata, find_examples
from .generate import (
    MODE_LABELS,
    build_pack,
    build_pack_from_items,
    regenerate_pack,
    write_pack_markdown,
)
from .packs import list_saved_packs, load_saved_pack, saved_pack_id
from .quality import evaluate_pack, flatten_pack_items
from .search import (
    load_trope_stats,
    record_as_json,
    related_tropes,
    resolve_trope,
    search_tropes,
    summarize_record,
    top_tropes,
)
from .utils import write_json

STATIC_DIR = Path(__file__).with_name("static")


class TropeWebState:
    def __init__(
        self,
        *,
        processed_dir: str | Path,
        curation_path: str | Path | None = None,
        enrichment_path: str | Path | None = None,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.enrichment_path = Path(enrichment_path) if enrichment_path else None
        self.records = load_trope_stats(self.processed_dir, enrichment_path=enrichment_path)
        self.enriched_record_count = sum(1 for record in self.records if record.get("llm_tags"))
        self.curation = load_curation(curation_path)


class TropeRequestHandler(BaseHTTPRequestHandler):
    server_version = "TropeEngine/0.1"

    @property
    def state(self) -> TropeWebState:
        return self.server.state  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path in {"/", "/index.html"}:
                self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            elif parsed.path == "/api/search":
                self._api_search(parsed.query)
            elif parsed.path == "/api/top":
                self._api_top(parsed.query)
            elif parsed.path == "/api/trope":
                self._api_trope(parsed.query)
            elif parsed.path == "/api/related":
                self._api_related(parsed.query)
            elif parsed.path == "/api/examples":
                self._api_examples(parsed.query)
            elif parsed.path == "/api/pack":
                self._api_pack(parsed.query)
            elif parsed.path == "/api/saved-packs":
                self._api_saved_packs()
            elif parsed.path == "/api/saved-pack":
                self._api_saved_pack(parsed.query)
            elif parsed.path == "/api/enrichment-status":
                self._api_enrichment_status()
            elif parsed.path == "/api/ai-status":
                self._api_ai_status(parsed.query)
            else:
                self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:  # pragma: no cover - exercised through manual UI/server checks
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            body = self._read_json_body()
            if parsed.path == "/api/regenerate-pack":
                self._api_regenerate_pack(body)
            elif parsed.path == "/api/check-pack":
                self._api_check_pack(body)
            elif parsed.path == "/api/save-pack":
                self._api_save_pack(body)
            elif parsed.path == "/api/import-pack":
                self._api_import_pack(body)
            elif parsed.path == "/api/export-enrichment-batch":
                self._api_export_enrichment_batch(body)
            elif parsed.path == "/api/ai-pack":
                self._api_ai_pack(body)
            else:
                self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:  # pragma: no cover - exercised through manual UI/server checks
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _api_search(self, query_string: str) -> None:
        query = _query(query_string)
        results = search_tropes(
            self.state.records,
            query=_one(query, "q", ""),
            role=_optional(query, "role"),
            genre=_optional(query, "genre"),
            flavor=_optional(query, "flavor"),
            risk=_optional(query, "risk"),
            min_examples=_int(query, "min_examples", 0),
            limit=_int(query, "limit", 25),
        )
        self._send_json({"results": results})

    def _api_top(self, query_string: str) -> None:
        query = _query(query_string)
        results = top_tropes(
            self.state.records,
            role=_optional(query, "role"),
            genre=_optional(query, "genre"),
            flavor=_optional(query, "flavor"),
            risk=_optional(query, "risk"),
            min_examples=_int(query, "min_examples", 0),
            sort=_one(query, "sort", "examples"),
            limit=_int(query, "limit", 25),
        )
        self._send_json({"results": results})

    def _api_trope(self, query_string: str) -> None:
        query = _query(query_string)
        trope = summarize_record(resolve_trope(self.state.records, _one(query, "id", "")), full_description=True)
        self._send_json({"trope": trope})

    def _api_related(self, query_string: str) -> None:
        query = _query(query_string)
        result = related_tropes(self.state.records, _one(query, "id", ""), limit=_int(query, "limit", 20))
        self._send_json(result)

    def _api_examples(self, query_string: str) -> None:
        query = _query(query_string)
        result = find_examples(
            self.state.processed_dir,
            _one(query, "id", ""),
            records=self.state.records,
            media=_optional(query, "media"),
            limit=_int(query, "limit", 8),
        )
        self._send_json(result)

    def _api_pack(self, query_string: str) -> None:
        query = _query(query_string)
        mode = _one(query, "mode", "serious")
        count = _int(query, "count", 16)
        seed = _int(query, "seed", 7)
        pack = build_pack(
            self.state.records,
            mode=mode,
            count=count,
            seed=seed,
            curation=self.state.curation,
        )
        self._send_json({"pack": pack})

    def _api_saved_packs(self) -> None:
        self._send_json({"packs": list_saved_packs(self.state.processed_dir)})

    def _api_saved_pack(self, query_string: str) -> None:
        query = _query(query_string)
        pack_id = _one(query, "id", "")
        pack = load_saved_pack(self.state.processed_dir, pack_id)
        self._send_json({"id": pack_id, "pack": pack})

    def _api_enrichment_status(self) -> None:
        default_enrichment_path = self.state.processed_dir / "trope_enrichment.jsonl"
        index_metadata = examples_index_metadata(self.state.processed_dir)
        self._send_json(
            {
                "loaded": self.state.enrichment_path is not None,
                "path": str(self.state.enrichment_path) if self.state.enrichment_path else None,
                "default_path": str(default_enrichment_path),
                "default_exists": default_enrichment_path.exists(),
                "enriched_records": self.state.enriched_record_count,
                "records": len(self.state.records),
                "examples_index": {
                    "exists": bool(index_metadata),
                    "path": str(self.state.processed_dir / "index" / "examples.sqlite3"),
                    "metadata": index_metadata,
                },
            }
        )

    def _api_ai_status(self, query_string: str) -> None:
        query = _query(query_string)
        self._send_json({"status": ai_assistant_status(model=_optional(query, "model"))})

    def _api_regenerate_pack(self, body: dict[str, Any]) -> None:
        mode = str(body.get("mode") or "serious")
        count = int(body.get("count") or 16)
        seed = int(body.get("seed") or 7)
        locked_items = [
            item
            for item in body.get("items", [])
            if isinstance(item, dict) and item.get("locked")
        ]
        pack = regenerate_pack(
            self.state.records,
            mode=mode,
            count=count,
            seed=seed,
            locked_items=locked_items,
            curation=self.state.curation,
        )
        self._send_json({"pack": pack})

    def _api_check_pack(self, body: dict[str, Any]) -> None:
        pack_value = body.get("pack")
        pack: dict[str, Any] = pack_value if isinstance(pack_value, dict) else {}
        items = body.get("items")
        mode = str(body.get("mode") or pack.get("mode") or "serious")
        if isinstance(items, list):
            pack = build_pack_from_items(
                [item for item in items if isinstance(item, dict)],
                mode=mode,
                curation=self.state.curation,
            )
        self._send_json({"quality": evaluate_pack(pack, mode=mode)})

    def _api_save_pack(self, body: dict[str, Any]) -> None:
        mode = str(body.get("mode") or "serious")
        name = str(body.get("name") or "custom-pack")
        raw_items = body.get("items") or []
        if not isinstance(raw_items, list):
            raise ValueError("items must be a list")
        pack = build_pack_from_items(
            [item for item in raw_items if isinstance(item, dict)],
            mode=mode,
            curation=self.state.curation,
        )
        source_pack_value = body.get("pack")
        source_pack: dict[str, Any] = source_pack_value if isinstance(source_pack_value, dict) else {}
        for field in ["label", "author_note", "lore_prompt", "outline_constraints"]:
            if source_pack.get(field):
                pack[field] = source_pack[field]
        pack["edited_tropes"] = raw_items
        pack["quality"] = evaluate_pack(pack, mode=mode)

        output_dir = self.state.processed_dir / "packs" / "custom"
        output_dir.mkdir(parents=True, exist_ok=True)
        slug = _slugify_filename(name)
        json_path = output_dir / f"{slug}.json"
        markdown_path = output_dir / f"{slug}.md"
        write_json(json_path, pack)
        write_pack_markdown(markdown_path, pack)
        self._send_json(
            {
                "pack": pack,
                "id": saved_pack_id(self.state.processed_dir, json_path),
                "outputs": {
                    "json": str(json_path),
                    "markdown": str(markdown_path),
                },
            }
        )

    def _api_import_pack(self, body: dict[str, Any]) -> None:
        source_pack_value = body.get("pack")
        source_pack: dict[str, Any] = source_pack_value if isinstance(source_pack_value, dict) else body
        pack = normalize_imported_pack(source_pack, curation=self.state.curation)
        self._send_json({"pack": pack})

    def _api_export_enrichment_batch(self, body: dict[str, Any]) -> None:
        limit = max(1, min(1000, int(body.get("limit") or 100)))
        min_examples = max(0, int(body.get("min_examples") or 25))
        output_path = self.state.processed_dir.parent / "enrichment" / "ui_enrichment_requests.jsonl"
        summary = export_enrichment_batch(
            self.state.processed_dir,
            out_path=output_path,
            query=str(body.get("query") or ""),
            role=_body_optional(body, "role"),
            genre=_body_optional(body, "genre"),
            min_examples=min_examples,
            limit=limit,
        )
        enrichment_output = self.state.processed_dir / "trope_enrichment.jsonl"
        self._send_json(
            {
                "summary": summary,
                "commands": {
                    "classify": f'python -m trope_engine classify-enrichment "{summary["output"]}" --out "{enrichment_output}" --model YOUR_MODEL_ID',
                    "serve": f'python -m trope_engine serve-ui --enrichment "{enrichment_output}"',
                },
            }
        )

    def _api_ai_pack(self, body: dict[str, Any]) -> None:
        raw_items = body.get("items") or []
        locked_items = [item for item in raw_items if isinstance(item, dict) and item.get("locked")]
        result = build_ai_pack(
            self.state.records,
            prompt=str(body.get("prompt") or ""),
            mode=str(body.get("mode") or "serious"),
            count=max(4, min(40, int(body.get("count") or 16))),
            candidate_limit=max(16, min(200, int(body.get("candidate_limit") or 80))),
            curation=self.state.curation,
            locked_items=locked_items,
            use_llm=bool(body.get("use_llm", True)),
            model=_body_optional(body, "model"),
            timeout=max(10, min(180, int(body.get("timeout") or 90))),
        )
        self._send_json(result)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self._send_json({"error": f"missing static file: {path}"}, status=HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: Any, *, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = record_as_json(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object.")
        return payload


class TropeHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], state: TropeWebState) -> None:
        super().__init__(server_address, TropeRequestHandler)
        self.state = state


def run_server(
    *,
    processed_dir: str | Path = "data/processed",
    host: str = "127.0.0.1",
    port: int = 8765,
    curation_path: str | Path | None = None,
    enrichment_path: str | Path | None = None,
) -> None:
    state = TropeWebState(
        processed_dir=processed_dir,
        curation_path=curation_path,
        enrichment_path=enrichment_path,
    )
    server = TropeHTTPServer((host, port), state)
    print(f"Serving trope UI at http://{host}:{port}")
    print(f"Loaded {len(state.records):,} trope records from {Path(processed_dir)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _query(query_string: str) -> dict[str, list[str]]:
    return parse_qs(query_string, keep_blank_values=False)


def _one(query: dict[str, list[str]], key: str, default: str) -> str:
    values = query.get(key)
    if not values:
        return default
    return values[0]


def _optional(query: dict[str, list[str]], key: str) -> str | None:
    value = _one(query, key, "").strip()
    return value or None


def _body_optional(body: dict[str, Any], key: str) -> str | None:
    value = str(body.get(key) or "").strip()
    return value or None


def normalize_imported_pack(
    source_pack: dict[str, Any],
    *,
    curation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(source_pack, dict):
        raise ValueError("Imported pack must be a JSON object.")

    mode = str(source_pack.get("mode") or "serious").strip().lower()
    if mode not in MODE_LABELS:
        allowed = ", ".join(sorted(MODE_LABELS))
        raise ValueError(f"Imported pack mode must be one of: {allowed}.")

    raw_items = flatten_pack_items(source_pack)
    if not raw_items:
        raise ValueError("Imported pack must include edited_tropes or trope_sections.")

    items = [_normalize_imported_item(item, index) for index, item in enumerate(raw_items, start=1)]
    pack = build_pack_from_items(items, mode=mode, curation=curation)
    pack["edited_tropes"] = items

    for field in ["label", "author_note", "lore_prompt", "selection_strategy"]:
        value = source_pack.get(field)
        if value:
            pack[field] = str(value)
    if isinstance(source_pack.get("genre"), str) and source_pack["genre"].strip():
        pack["genre"] = source_pack["genre"].strip()
    if isinstance(source_pack.get("outline_constraints"), list):
        pack["outline_constraints"] = [str(item) for item in source_pack["outline_constraints"] if item]
    if isinstance(source_pack.get("ai_assistant"), dict):
        pack["ai_assistant"] = source_pack["ai_assistant"]

    pack["quality"] = evaluate_pack(pack, mode=mode)
    return pack


def _normalize_imported_item(item: dict[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"Imported pack item {index} must be an object.")
    normalized = dict(item)
    if not normalized.get("name") and normalized.get("display_name"):
        normalized["name"] = normalized["display_name"]
    if not normalized.get("name"):
        raise ValueError(f"Imported pack item {index} must include a name.")
    normalized["name"] = str(normalized["name"])
    if normalized.get("trope_id") is not None:
        normalized["trope_id"] = str(normalized["trope_id"])
    normalized["role"] = str(normalized.get("role") or normalized.get("_assigned_role") or "plot")
    normalized["locked"] = bool(normalized.get("locked", False))
    return normalized


def _int(query: dict[str, list[str]], key: str, default: int) -> int:
    value = _one(query, key, "")
    try:
        return int(value)
    except ValueError:
        return default


def _slugify_filename(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-._").lower()
    return slug or "custom-pack"
