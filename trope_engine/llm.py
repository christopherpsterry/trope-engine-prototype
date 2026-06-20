from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .enrichment import apply_enrichment
from .utils import iter_jsonl, write_jsonl

DEFAULT_RESPONSES_URL = "https://api.openai.com/v1/responses"


TROPE_ENRICHMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["trope_id", "llm_tags", "notes"],
    "properties": {
        "trope_id": {"type": "string"},
        "llm_tags": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "narrative_roles",
                "genre_fit",
                "emotional_flavors",
                "overuse_risk",
                "parody_potential",
                "inversion_potential",
                "fantasy_story_fit",
                "novel_prompt_usefulness",
                "content_notes",
            ],
            "properties": {
                "narrative_roles": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "genre_fit": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "emotional_flavors": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "overuse_risk": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                },
                "parody_potential": {"type": "number", "minimum": 0, "maximum": 1},
                "inversion_potential": {"type": "number", "minimum": 0, "maximum": 1},
                "fantasy_story_fit": {"type": "number", "minimum": 0, "maximum": 1},
                "novel_prompt_usefulness": {"type": "number", "minimum": 0, "maximum": 1},
                "content_notes": {"type": "string"},
            },
        },
        "notes": {"type": "string"},
    },
}


def classify_enrichment_requests(
    input_path: str | Path,
    *,
    out_path: str | Path,
    model: str | None = None,
    api_key: str | None = None,
    api_url: str = DEFAULT_RESPONSES_URL,
    limit: int | None = None,
    request_delay: float = 0.0,
    timeout: int = 90,
) -> dict[str, Any]:
    resolved_model = model or os.environ.get("OPENAI_MODEL")
    if not resolved_model:
        raise ValueError("Set --model or OPENAI_MODEL before calling the LLM enrichment client.")
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not resolved_key:
        raise ValueError("Set OPENAI_API_KEY before calling the LLM enrichment client.")

    outputs: list[dict[str, Any]] = []
    for index, request_record in enumerate(iter_jsonl(input_path), start=1):
        if limit is not None and len(outputs) >= limit:
            break
        result = classify_one_request(
            request_record,
            model=resolved_model,
            api_key=resolved_key,
            api_url=api_url,
            timeout=timeout,
        )
        outputs.append(result)
        if request_delay > 0 and index:
            time.sleep(request_delay)

    count = write_jsonl(out_path, outputs)
    normalized_summary = apply_enrichment(out_path, out_path=out_path)
    return {
        "input": str(input_path),
        "output": str(out_path),
        "model": resolved_model,
        "classified": count,
        "normalized": normalized_summary["enriched_tropes"],
    }


def classify_one_request(
    request_record: dict[str, Any],
    *,
    model: str,
    api_key: str,
    api_url: str = DEFAULT_RESPONSES_URL,
    timeout: int = 90,
) -> dict[str, Any]:
    return call_structured_response(
        schema_name="trope_enrichment",
        schema=TROPE_ENRICHMENT_SCHEMA,
        system_prompt=(
            "You classify narrative tropes for a fantasy novel planning engine. "
            "Return only the requested structured JSON. Keep labels concise and practical."
        ),
        user_payload=request_record,
        model=model,
        api_key=api_key,
        api_url=api_url,
        timeout=timeout,
    )


def call_structured_response(
    *,
    schema_name: str,
    schema: dict[str, Any],
    system_prompt: str,
    user_payload: dict[str, Any],
    model: str,
    api_key: str,
    api_url: str = DEFAULT_RESPONSES_URL,
    timeout: int = 90,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "input": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": schema,
            }
        },
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        api_url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API error {exc.code}: {error_body}") from exc

    return extract_structured_response(json.loads(body))


def extract_structured_response(response: dict[str, Any]) -> dict[str, Any]:
    output_text = response.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return json.loads(output_text)

    for output_item in response.get("output", []):
        for content in output_item.get("content", []):
            if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                return json.loads(content["text"])
            if isinstance(content.get("json"), dict):
                return content["json"]

    raise ValueError("Could not find structured JSON in LLM response.")
