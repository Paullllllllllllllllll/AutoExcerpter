"""The capability table reproduces the recorded capability of every model id.

``data/capability_expectations.json`` covers every family prefix, dated
variants and unknown ids: bare, ``provider:``-prefixed, ``vendor/model`` and
``models/gemini-*``. The shared table test checks the settled facts only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autoexcerpter.llm.capabilities import detect_capabilities, detect_provider

_DATA = Path(__file__).parent / "data" / "capability_expectations.json"


def _recorded(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def test_the_table_matches_the_recorded_capabilities() -> None:
    rows: list[dict[str, Any]] = json.loads(_DATA.read_text(encoding="utf-8"))
    assert len(rows) > 150
    for row in rows:
        model = row["model"]
        caps = detect_capabilities(model)
        found: dict[str, Any] = {
            "model": caps.model_name,
            "provider": detect_provider(model),
            "extras": dict(caps.extras),
        }
        for name in row.keys() - found.keys():
            found[name] = _recorded(getattr(caps, name))
        assert found == {"extras": {}, **row}, model
