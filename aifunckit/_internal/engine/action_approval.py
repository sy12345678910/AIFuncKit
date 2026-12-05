from __future__ import annotations

import inspect
from typing import Awaitable, Callable, Optional


ApprovalCallback = Callable[[str, dict], Awaitable[bool] | bool]


class ActionApprovalStrategy:
    """Approve action execution through metadata and an optional human/host callback."""

    def __init__(self, callback: Optional[ApprovalCallback] = None) -> None:
        self.callback = callback

    async def approve(
        self,
        action_name: str,
        args: dict,
        is_acceptable_by_default: bool,
    ) -> bool:
        if not is_acceptable_by_default:
            if self.callback is None:
                return False

        if self.callback is None:
            return True

        decision = self.callback(action_name, args)
        if inspect.isawaitable(decision):
            decision = await decision
        return bool(decision)
