"""The capability check of the transcription model."""

import pytest

from autoexcerpter.llm.capabilities import (
    CapabilityError,
    detect_capabilities,
    ensure_image_support,
)


def test_a_model_without_image_input_is_refused() -> None:
    ensure_image_support("gpt-4o", detect_capabilities("gpt-4o"))
    with pytest.raises(CapabilityError, match="o3-mini.*does not support image inputs"):
        ensure_image_support("o3-mini", detect_capabilities("o3-mini"))
