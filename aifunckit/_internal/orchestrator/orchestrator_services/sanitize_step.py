from __future__ import annotations

from aifunckit._internal.log_config import logger
from aifunckit._internal.orchestrator.orchestrator_services.base_pipeline_service import BasePipelineServiceClass
from aifunckit._internal.orchestrator.services.sanitizer import PromptSanitizer
from aifunckit._internal.schemas.pipeline_context import PipelineContext
from aifunckit.exceptions.prompt_exeption import PromptInjectionError, TooLongPromptError


class SanitizePromptStep(BasePipelineServiceClass):
    """CoR step: sanitize user_prompt and reject oversized or injected prompts."""

    def __init__(self, sanitizer: PromptSanitizer) -> None:
        self.sanitizer = sanitizer

    async def execute(self, context: PipelineContext) -> None:
        try:
            sanitized_prompt = self.sanitizer.sanitize(context.user_prompt)
        except (PromptInjectionError, TooLongPromptError):
            logger.error("Rejected user prompt before decomposition")
            raise
        context.user_prompt = sanitized_prompt
        if context.prompt is not None:
            context.prompt.user_prompt = sanitized_prompt
