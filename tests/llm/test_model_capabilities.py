"""The image check of the transcription model."""

import pytest

from autoexcerpter.llm.capabilities import CapabilityError, ensure_image_support


@pytest.mark.parametrize(
    ("model", "declared"),
    [("gpt-4o", None), ("gpt-7-foo", None), ("my-model", True)],
    ids=["known", "unknown", "endpoint"],
)
def test_a_model_that_may_take_images_passes(model: str, declared: bool | None) -> None:
    ensure_image_support(model, declared)


@pytest.mark.parametrize(
    ("model", "declared"), [("gpt-6.2-cyber", None), ("gpt-4o", False)]
)
def test_a_model_without_image_input_is_refused(
    model: str, declared: bool | None
) -> None:
    with pytest.raises(CapabilityError, match=f"{model}.*does not support image"):
        ensure_image_support(model, declared)
