from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def list_saved_packs(processed_dir: str | Path) -> list[dict[str, Any]]:
    packs_dir = Path(processed_dir) / "packs"
    if not packs_dir.exists():
        return []

    paths = sorted([*packs_dir.glob("*.json"), *(packs_dir / "custom").glob("*.json")])
    packs = []
    for path in paths:
        try:
            pack = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        relative_id = _pack_id(packs_dir, path)
        packs.append(
            {
                "id": relative_id,
                "name": path.stem,
                "kind": "custom" if path.parent.name == "custom" else "generated",
                "label": pack.get("label") or path.stem,
                "mode": pack.get("mode"),
                "trope_count": pack.get("trope_count") or _pack_item_count(pack),
                "modified_at": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
                "path": str(path),
            }
        )
    packs.sort(key=lambda item: (item["kind"] != "custom", item["label"]))
    return packs


def load_saved_pack(processed_dir: str | Path, pack_id: str) -> dict[str, Any]:
    packs_dir = Path(processed_dir) / "packs"
    target = _resolve_pack_path(packs_dir, pack_id)
    if not target.exists():
        raise FileNotFoundError(f"Saved pack does not exist: {pack_id}")
    return json.loads(target.read_text(encoding="utf-8"))


def saved_pack_id(processed_dir: str | Path, path: str | Path) -> str:
    return _pack_id(Path(processed_dir) / "packs", Path(path))


def _pack_id(packs_dir: Path, path: Path) -> str:
    relative = path.resolve().relative_to(packs_dir.resolve())
    return relative.with_suffix("").as_posix()


def _resolve_pack_path(packs_dir: Path, pack_id: str) -> Path:
    normalized_id = str(pack_id).replace("\\", "/").removesuffix(".json").strip("/")
    if not normalized_id or normalized_id.startswith("../") or "/../" in normalized_id:
        raise ValueError("Invalid saved pack id.")

    target = (packs_dir / f"{normalized_id}.json").resolve()
    resolved_root = packs_dir.resolve()
    if target != resolved_root and resolved_root not in target.parents:
        raise ValueError("Invalid saved pack id.")
    return target


def _pack_item_count(pack: dict[str, Any]) -> int:
    if isinstance(pack.get("edited_tropes"), list):
        return len(pack["edited_tropes"])
    return sum(len(items) for items in (pack.get("trope_sections") or {}).values())
