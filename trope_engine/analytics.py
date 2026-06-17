from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from .tagging import tag_trope
from .utils import iter_jsonl, write_json, write_jsonl


def compute_analytics(
    processed_dir: str | Path = "data/processed",
    *,
    top_pairs: int = 10000,
    max_tropes_per_work: int = 40,
) -> dict[str, Any]:
    directory = Path(processed_dir)
    trope_path = directory / "tropes.jsonl"
    examples_path = directory / "examples.jsonl"
    if not trope_path.exists() or not examples_path.exists():
        raise FileNotFoundError("Run normalize before analytics so tropes.jsonl and examples.jsonl exist.")

    tropes = {record["trope_id"]: record for record in iter_jsonl(trope_path)}

    example_counts: Counter[str] = Counter()
    media_counts: dict[str, Counter[str]] = defaultdict(Counter)
    work_trope_counts: dict[str, Counter[str]] = defaultdict(Counter)
    trope_work_ids: dict[str, set[str]] = defaultdict(set)
    media_totals: Counter[str] = Counter()

    for example in iter_jsonl(examples_path):
        trope_id = example["trope_id"]
        work_id = example["work_id"]
        media = example["media"]
        example_counts[trope_id] += 1
        media_counts[trope_id][media] += 1
        media_totals[media] += 1
        work_trope_counts[work_id][trope_id] += 1
        trope_work_ids[trope_id].add(work_id)

    pair_counts: Counter[tuple[str, str]] = Counter()
    skipped_dense_works = 0
    for counter in work_trope_counts.values():
        top_tropes = [trope_id for trope_id, _count in counter.most_common(max_tropes_per_work)]
        if len(counter) > max_tropes_per_work:
            skipped_dense_works += 1
        for left, right in combinations(sorted(top_tropes), 2):
            pair_counts[(left, right)] += 1

    top_pair_records: list[dict[str, Any]] = []
    neighbors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (left, right), count in pair_counts.most_common(top_pairs):
        left_work_count = len(trope_work_ids[left])
        right_work_count = len(trope_work_ids[right])
        union_count = left_work_count + right_work_count - count
        jaccard = count / union_count if union_count else 0.0
        record = {
            "left_trope_id": left,
            "left_trope": tropes.get(left, {}).get("display_name", left),
            "right_trope_id": right,
            "right_trope": tropes.get(right, {}).get("display_name", right),
            "shared_work_count": count,
            "jaccard": round(jaccard, 5),
        }
        top_pair_records.append(record)
        neighbors[left].append(
            {
                "trope_id": right,
                "name": record["right_trope"],
                "shared_work_count": count,
                "jaccard": record["jaccard"],
            }
        )
        neighbors[right].append(
            {
                "trope_id": left,
                "name": record["left_trope"],
                "shared_work_count": count,
                "jaccard": record["jaccard"],
            }
        )

    max_examples = max(example_counts.values(), default=0)
    stat_records: list[dict[str, Any]] = []
    all_trope_ids = set(tropes) | set(example_counts)
    for trope_id in all_trope_ids:
        trope = tropes.get(
            trope_id,
            {
                "trope_id": trope_id,
                "name": trope_id,
                "display_name": trope_id,
                "description": "",
            },
        )
        example_count = example_counts[trope_id]
        work_count = len(trope_work_ids[trope_id])
        tags = tag_trope(
            trope.get("name", trope_id),
            trope.get("description", ""),
            example_count=example_count,
            work_count=work_count,
            max_example_count=max_examples,
        )
        stat_records.append(
            {
                "trope_id": trope_id,
                "name": trope.get("name", trope_id),
                "display_name": trope.get("display_name", trope_id),
                "slug": trope.get("slug", trope_id.lower()),
                "description": trope.get("description", ""),
                "example_count": example_count,
                "work_count": work_count,
                "media_counts": dict(sorted(media_counts[trope_id].items())),
                "heuristic_tags": tags,
                "top_cooccurring_tropes": neighbors[trope_id][:10],
            }
        )

    stat_records.sort(key=lambda item: (-item["example_count"], item["display_name"]))

    stats_count = write_jsonl(directory / "trope_stats.jsonl", stat_records)
    pair_count = write_jsonl(directory / "cooccurrence.jsonl", top_pair_records)
    summary = {
        "processed_dir": str(directory),
        "trope_stats": stats_count,
        "cooccurrence_pairs": pair_count,
        "examples": sum(example_counts.values()),
        "works": len(work_trope_counts),
        "media_totals": dict(sorted(media_totals.items())),
        "settings": {
            "top_pairs": top_pairs,
            "max_tropes_per_work": max_tropes_per_work,
            "dense_works_capped_for_cooccurrence": skipped_dense_works,
        },
        "outputs": {
            "trope_stats": str(directory / "trope_stats.jsonl"),
            "cooccurrence": str(directory / "cooccurrence.jsonl"),
        },
    }
    write_json(directory / "analytics_summary.json", summary)
    return summary
