"""Rollout loop and prompt format.

`loop` imports verl and ray at module scope, so it is NOT imported here: pulling
in `pvigil.agent` must stay cheap for code that only wants the prompt. Import the
loop explicitly where you need it:

    from pvigil.agent.loop import PVigilAgentLoop
"""

from .prompts import SYSTEM_PROMPT, TOOL_CALL_RE, render_evidence_pack_prefix

__all__ = ["SYSTEM_PROMPT", "TOOL_CALL_RE", "render_evidence_pack_prefix"]
