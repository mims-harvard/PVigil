"""The single source of truth for the PVigil turn format.

Four code paths generate, train, evaluate and roll out on this format: the SFT
data builder, the SFT trainer, the evaluation runner and the RL agent loop. They
each used to define the system prompt separately, and they drifted -- the model
was trained on one prompt and rolled out on another, which makes both the
evaluation scores and the RL initialisation meaningless without announcing it.

This module is the one place that defines the format. Import from here:

    from pvigil.agent.prompts import SYSTEM_PROMPT, render_evidence_pack_prefix, TOOL_CALL_RE

The md5 check below fails loudly at import if the prompt ever drifts from the one
the SFT data was built with. That guard is the whole point of the module.
"""

import hashlib
import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))

# The one system prompt. Every path reads it from here -- the SFT builder, the
# RL rollout, the evaluator and the inference loop -- so that none of them can
# quietly train or run on a different one.
#
# DYNAMIC PROMPT SWAP: point PVIGIL_SYSTEM_PROMPT_FILE at a different .txt to run the
# WHOLE pipeline (SFT-data build, eval, RL rollout) on a new prompt — because every
# path imports SYSTEM_PROMPT from here, they all move together and stay consistent.
SYSTEM_PROMPT_PATH = os.environ.get(
    "PVIGIL_SYSTEM_PROMPT_FILE", os.path.join(_HERE, "system_prompt.txt"))

# A consistency lock, not a hardcoded constant. Loading a prompt whose md5 does
# not match is refused by default, because that silent drift is the bug this
# module exists to prevent. To change the prompt deliberately, set
# PVIGIL_PROMPT_MD5 to the new md5 to re-lock on it, or to "any" to skip the
# check; the md5 is printed either way.
# Locked to system_prompt.txt as shipped. The lock is a pair: whoever changes the
# prompt must re-lock, so that the SFT builder, the trainer, the evaluator and
# the RL loop all move together instead of one of them drifting unnoticed.
#
# NOTE for reproduction: the research tree pinned three different md5s across its
# launchers (0433959b, 50390dfd, 76e875ba) because the prompt changed over the
# project and each run locked onto whatever it used. The value below is the file
# in this repository. Which prompt produced the released checkpoint is recorded
# with the checkpoint, not here -- if you are reproducing a specific result, take
# the prompt from there and set PVIGIL_PROMPT_MD5 accordingly.
EXPECTED_SYSTEM_PROMPT_MD5 = os.environ.get(
    "PVIGIL_PROMPT_MD5", "0433959b0a06b2d127949d8f705e78a3")

with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as _f:
    SYSTEM_PROMPT = _f.read()

_got_md5 = hashlib.md5(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
if EXPECTED_SYSTEM_PROMPT_MD5.strip().lower() in ("any", "none", "skip", ""):
    import sys as _sys
    print(f"[pvigil.prompts] prompt file={SYSTEM_PROMPT_PATH} md5={_got_md5} "
          f"len={len(SYSTEM_PROMPT)} (md5 lock DISABLED via PVIGIL_PROMPT_MD5)", file=_sys.stderr)
elif _got_md5 != EXPECTED_SYSTEM_PROMPT_MD5:
    raise RuntimeError(
        f"pvigil.prompts: SYSTEM_PROMPT md5 {_got_md5} != expected "
        f"{EXPECTED_SYSTEM_PROMPT_MD5}. The prompt at {SYSTEM_PROMPT_PATH} has drifted "
        "from the training data. Refusing to load a mismatched prompt (this guard "
        "exists because SFT/eval/RL silently diverged before). If you intentionally "
        "retrained on a new prompt, set PVIGIL_PROMPT_MD5 to its md5 (and PVIGIL_SYSTEM_PROMPT_FILE "
        "to its path) so the whole pipeline re-locks on the new prompt together."
    )

if "<think>" not in SYSTEM_PROMPT:
    import sys as _sys
    print(f"[pvigil.prompts] WARNING: prompt {SYSTEM_PROMPT_PATH} has no '<think>' instruction",
          file=_sys.stderr)


def render_evidence_pack_prefix(evidence_text: str, search_count: int) -> str:
    """The EVIDENCE PACK prefix exactly as the SFT model learned to consume it
    (delivered as a role='user' turn). Call sites append their own trailing
    instruction text; this is the shared, must-match prefix.
    """
    return f"EVIDENCE PACK (search #{search_count}):\n{evidence_text}\n\n"


# --- Parsing the model's generated reasoning trace (read direction) ----------
# These must match what the agent emits so rollout (tool execution) and the
# reward function extract the same spans.
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
REASONING_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL)
EVIDENCE_RE = re.compile(r"<evidence\b[^>]*>(.*?)</evidence>", re.DOTALL)


def extract_tool_call(text: str):
    """Return the first tool-call JSON string, or None."""
    m = TOOL_CALL_RE.search(text)
    return m.group(1) if m else None
