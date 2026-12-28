"""Ask the transcription provider about a candidate PDF page before rendering."""

from __future__ import annotations

import base64

from autoexcerpter.common.provider_requests import (
    Part,
    check_request_size,
    message_content,
    request_params,
)
from autoexcerpter.common.structured import StructuredRequest
from autoexcerpter.imaging.question import Question
from autoexcerpter.llm.caller import CallEnv
from autoexcerpter.llm.options import request_plan
from autoexcerpter.llm.types import PhaseModel


async def ask_orientation(
    env: CallEnv, phase: PhaseModel, question: Question
) -> str | None:
    """Use normal transport retries and the provider's lowest reasoning effort."""
    from langchain_core.messages import HumanMessage

    caller = env.caller("orientation", phase)
    options = {**phase.options, "reasoning": {"effort": "none"}}
    plan = request_plan(caller.provider, phase.name, options, phase.service_tier)
    parts = [
        Part(text=question.prompt),
        Part(
            data=base64.b64encode(question.jpeg).decode("ascii"),
            mime="image/jpeg",
            detail="original",
        ),
    ]
    check_request_size(plan, "", parts)
    result = await caller.call(
        [HumanMessage(content=message_content(plan, parts))],
        StructuredRequest(
            provider=caller.provider,
            response_format="text",
            invoke_kwargs=request_params(plan),
        ),
        label="PDF orientation",
    )
    if not result.ok:
        return None
    answer = result.text.strip()
    return answer if answer in question.turns or answer == "UNSURE" else "invalid"
