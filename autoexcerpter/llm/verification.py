"""Check the summary model's verdicts and apply them in draft order."""

from __future__ import annotations

from typing import Any

from autoexcerpter.llm.prompts import PROMPTS_DIR, render_prompt_with_schema

VERIFICATION_SCHEMA: dict[str, Any] = {
    "name": "summary_verification",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "checks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["keep", "correct", "remove"],
                        },
                        "replacement": {"type": ["string", "null"]},
                    },
                    "required": ["action", "replacement"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["checks"],
        "additionalProperties": False,
    },
}


def verification_prompt() -> str:
    """Return the instructions and verdict schema for a second summary pass."""
    text = (PROMPTS_DIR / "summary_verification_prompt.txt").read_text(encoding="utf-8")
    return render_prompt_with_schema(text, VERIFICATION_SCHEMA["schema"])


def checked_bullets(draft: list[str], data: dict[str, Any]) -> list[str]:
    """Apply one verdict per draft bullet, preserving accepted text exactly.

    Raises:
        ValueError: The response lacks a valid verdict for any bullet or
            contains extra fields or verdicts.
    """
    checks = data.get("checks")
    if data.keys() != {"checks"} or not isinstance(checks, list):
        raise ValueError("expected an object containing only a checks array")
    if len(checks) != len(draft):
        raise ValueError(f"expected {len(draft)} checks, received {len(checks)}")

    bullets: list[str] = []
    for index, (original, check) in enumerate(zip(draft, checks, strict=True), 1):
        if not isinstance(check, dict) or check.keys() != {"action", "replacement"}:
            raise ValueError(f"check {index} needs only action and replacement")
        action, replacement = check["action"], check["replacement"]
        if action == "correct":
            if not isinstance(replacement, str) or not replacement.strip():
                raise ValueError(f"check {index} needs a nonempty correction")
            bullets.append(replacement.strip())
        elif action in ("keep", "remove") and replacement is None:
            if action == "keep":
                bullets.append(original)
        else:
            raise ValueError(f"invalid action or replacement for check {index}")
    return bullets
