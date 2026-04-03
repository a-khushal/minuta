from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from dotenv import load_dotenv

try:
    from src.schema import MeetingOutput
except ModuleNotFoundError:
    from schema import MeetingOutput

SYSTEM_PROMPT = """
You extract structured meeting outputs.
Return ONLY valid JSON (no markdown, no code fences, no extra text).

Use exactly this schema:
{
  "meeting_title": "string",
  "date": "YYYY-MM-DD",
  "participants": ["string"],
  "decisions": ["string"],
  "action_items": [
    {
      "task": "string",
      "owner": "string or null",
      "deadline": "YYYY-MM-DD or null",
      "priority": "high | medium | low",
      "owner_uncertain": "boolean",
      "deadline_uncertain": "boolean"
    }
  ],
  "summary": "string"
}

Rules:
- Extract participants from attendee lists and speaker labels (e.g., "Priya:").
- Use ISO date format (YYYY-MM-DD) for meeting date and deadlines.
- Resolve relative deadlines using the meeting date.
- If owner is missing/unclear: owner=null and owner_uncertain=true.
- If deadline is missing/unclear: deadline=null and deadline_uncertain=true.
- If clear: corresponding _uncertain flag=false.
- Default priority to "medium" when unclear.
"""


def _extract_json_block(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in model output.")
    return text[start : end + 1]


def _call_llm_for_json(
    transcript: str,
    model: str,
    api_key: str,
    previous_error: str | None = None,
) -> str:
    user_prompt = f"Transcript:\n{transcript}\n"
    if previous_error:
        user_prompt += (
            "\nPrevious attempt failed schema validation. Return corrected JSON only.\n"
            f"Validation error: {previous_error}\n"
        )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"{SYSTEM_PROMPT.strip()}\n\n"
                            "Now extract from this transcript:\n"
                            f"{user_prompt}"
                        )
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }

    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="ignore")
        raise ValueError(f"Gemini API error {exc.code}: {error_body}") from exc

    parts: list[str] = []
    for candidate in data.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            text = part.get("text")
            if text:
                parts.append(text)

    if not parts:
        raise ValueError("Gemini returned no text response.")

    return _extract_json_block("\n".join(parts))


def _enforce_uncertainty_defaults(payload: dict[str, Any]) -> dict[str, Any]:
    items = payload.get("action_items")
    if not isinstance(items, list):
        return payload

    for item in items:
        if not isinstance(item, dict):
            continue
        owner = item.get("owner")
        deadline = item.get("deadline")

        if "owner_uncertain" not in item:
            item["owner_uncertain"] = owner is None
        if "deadline_uncertain" not in item:
            item["deadline_uncertain"] = deadline is None

    return payload


def extract_meeting_data(
    transcript: str,
    model: str | None = None,
    max_retries: int = 2,
) -> MeetingOutput:
    if not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    load_dotenv()
    model_name = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) before running.")

    previous_error: str | None = None
    for attempt in range(max_retries + 1):
        raw_json = _call_llm_for_json(
            transcript=transcript,
            model=model_name,
            api_key=api_key,
            previous_error=previous_error,
        )
        try:
            payload: dict[str, Any] = json.loads(raw_json)
            payload = _enforce_uncertainty_defaults(payload)
            return MeetingOutput.model_validate(payload)
        except Exception as exc:
            previous_error = str(exc)
            if attempt == max_retries:
                raise ValueError(
                    f"Failed to produce schema-valid output after {max_retries + 1} attempts."
                ) from exc

    raise RuntimeError("Unexpected extractor state.")


if __name__ == "__main__":
    sample_transcript = """
    Meeting: Weekly product sync
    Date: April 3, 2026
    Participants: Priya, Rohan

    Priya: I will finalize the release notes by next Tuesday.
    Rohan: I should share the customer feedback doc by Monday.
    Decision: Ship beta to 20 users first.
    """
    result = extract_meeting_data(sample_transcript)
    print(result.model_dump_json(indent=2))
