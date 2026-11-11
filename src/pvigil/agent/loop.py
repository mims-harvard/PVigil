"""The rollout loop of the RL environment, as a verl AgentLoop.

Action space: <tool_call>, then <reasoning> with <evidence>, then <answer>.

    <tool_call> -> <reasoning>/<evidence> -> <tool_call> -> ... -> <answer>

Design:
  - the model plans freely inside <think> before it acts
  - <reasoning> carries one claim, which is checked against the records
    attached to it
  - <evidence> is paired with the <reasoning> block immediately before it
  - at least one query is required, which the reward enforces
  - <think> is not checked against the records, so planning stays free and
    still receives gradients

The system prompt comes from pvigil.agent.prompts, which is md5-guarded, and
the reward is computed here in the rollout worker rather than in the driver,
because it depends on the trace and the driver never sees the trace.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

import ray
from omegaconf import OmegaConf
from transformers import AutoProcessor, AutoTokenizer

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    AsyncLLMServerManager,
    DictConfigWrap,
    register,
)
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.utils.tool_registry import initialize_tools_from_config
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


# ============================================================================
# Constants
# ============================================================================

# Which tag the model writes its planning in. <think> is native to Qwen3, and
# the Qwen3 chat template strips it out of the history, so that content never
# reaches the loss. <thinking> is unknown to that template and survives the
# per-message render. Set PVIGIL_THINK_TAG to whichever the checkpoint writes.
_THINK_TAG = os.environ.get("PVIGIL_THINK_TAG", "think")

MAX_SEARCH_ROUNDS = 10      # Max number of tool calls per episode
MAX_REASONING_STEPS = 15   # Max total <reasoning> blocks
MIN_REASONING_STEPS = 3    # Minimum expected reasoning blocks (raised for depth)

# Task-level canonical sources mirrored from the reward so the rollout can
# keep investigating instead of allowing an early answer after one search.
TASK_REQUIRED_TOOLS = {
    "meddra_coding":           {"M"},
    "expectedness_assessment": {"L"},
    "dili_assessment":         {"L", "G"},
    "causality_assessment":    {"G"},
    "pregnancy_safety":        {"L"},
    "medication_error":        {"G"},
    "pediatric_assessment":    {"L"},
    "seriousness_assessment":  {"G"},
    "expedited_reporting":     {"G"},
}

TOOL_PREFIX_NAMES = {
    "L": "drug_label",
    "K": "kg",
    "F": "faers",
    "M": "meddra",
    "G": "guideline",
}

TOOL_NAME_TO_PREFIX = {
    "retrieve_drug_label": "L",
    "search_drug_label": "L",
    "lookup_drug_pharmacology": "L",
    "search_drug_adverse_effects": "K",
    "search_drug_interactions": "K",
    "search_drug_class_safety": "K",
    "retrieve_guideline": "G",
    "search_pv_guideline": "G",
    "search_clinical_guideline": "G",
    "retrieve_kg": "K",
    "retrieve_faers": "F",
    "search_faers_signal": "F",
    "retrieve_meddra": "M",
    "lookup_meddra_code": "M",
}

TOOL_NAME_TO_CAPABILITY = {
    "retrieve_drug_label": "label", "search_drug_label": "label",
    "lookup_drug_pharmacology": "pharmacology",
    "search_drug_adverse_effects": "known_safety",
    "search_drug_interactions": "interactions",
    "search_drug_class_safety": "class_safety",
    "retrieve_guideline": "guideline", "search_pv_guideline": "pv_guideline",
    "search_clinical_guideline": "clinical_guideline", "retrieve_kg": "kg",
    "retrieve_faers": "faers", "search_faers_signal": "faers",
    "retrieve_meddra": "meddra", "lookup_meddra_code": "meddra",
}


def _required_tools_for_data_source(data_source: Any) -> set[str]:
    if not isinstance(data_source, str):
        return set()
    data_source = data_source.strip().lower().removeprefix("pv_")
    best = ""
    for key in TASK_REQUIRED_TOOLS:
        if data_source.startswith(key) and len(key) > len(best):
            best = key
    return TASK_REQUIRED_TOOLS.get(best, set())


# ============================================================================
# Shared evidence cache
# ============================================================================

@ray.remote
class _SharedEvidenceCache:
    def __init__(self, max_size: int = 60000):
        from collections import OrderedDict
        self._cache: "OrderedDict[str, Any]" = OrderedDict()
        self._max_size = max_size

    def get(self, key: str):
        if key not in self._cache:
            return None
        self._cache.move_to_end(key)
        return self._cache[key]

    def set(self, key: str, value: Any) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = value
        if len(self._cache) > self._max_size:
            self._cache.popitem(last=False)


_SHARED_CACHE_NAME = "pv_evidence_cache"

# Per-evidence-item character cap shown to the model. A drug-label table or a
# guideline section is routinely longer than a short cap, and a cut falls
# mid-row or mid-sentence. This changes what the model can read, not just a
# buffer size, so set it explicitly to whatever a run used when reproducing
# that run's numbers.
_EVIDENCE_ITEM_CHARS = int(os.getenv("PVIGIL_EVIDENCE_ITEM_CHARS", "2000"))


def _get_or_create_shared_cache():
    try:
        if not ray.is_initialized():
            return None
        try:
            return ray.get_actor(_SHARED_CACHE_NAME)
        except Exception:
            return _SharedEvidenceCache.options(
                name=_SHARED_CACHE_NAME, lifetime="detached", get_if_exists=True
            ).remote(max_size=60000)
    except Exception:
        return None


# ============================================================================
# State machine
# ============================================================================

class AgentState(Enum):
    PENDING    = "pending"
    GENERATING = "generating"
    SEARCHING  = "searching"       # Executing a <tool_call>
    TERMINATED = "terminated"


# ============================================================================
# Trace parsing
# ============================================================================

# Tags parsed by regex: <think>/<analyze>, <reasoning>, <evidence>/<cite>, <answer>.
# Tool calls are parsed by VERL's HermesToolParser (tool_parser.py), NOT here —
# see _handle_generating where we inject synthetic "search" blocks into
# ad.all_blocks using the canonical tool_calls list. Duplicating a <tool_call>
# regex here would be redundant and could drift from VERL's parser.
# Both <evidence> and <cite> are recognized (backward compat with training rollouts).
# <think>, <thinking> and <analyze> are all recognized, through one alternation,
# so that checkpoints written against either tag share a parser.
# parse_block_sequence emits type=="think" for all of them.
_THINK_PAT     = re.compile(r"<think(?:ing)?>(.*?)</think(?:ing)?>", re.DOTALL)
_ANALYZE_PAT   = re.compile(r"<analyze>(.*?)</analyze>", re.DOTALL)
# Legacy: if any rollouts ever use explicit <search> tags, still parse them.
_SEARCH_PAT    = re.compile(
    r'<search(?:\s+name=["\']?([^"\'>\s]+)["\']?)?\s*>(.*?)</search>', re.DOTALL
)
_TOOL_CALL_PAT = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_REASONING_PAT = re.compile(r"<reasoning\b[^>]*>(.*?)</reasoning>", re.DOTALL)
_EVIDENCE_PAT  = re.compile(r"<evidence\b[^>]*>(.*?)</evidence>", re.DOTALL)
_CITE_PAT      = re.compile(r"<cite\b[^>]*>(.*?)</cite>", re.DOTALL)
_ANSWER_PAT    = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# Evidence item parsing: <item ref_id="G1" source="guideline"/> or [G1] bracket style
_ITEM_PAT        = re.compile(r'<item\b([^/]*)/?>', re.DOTALL)
_REF_ID_ATTR_PAT = re.compile(r'ref_id=["\']([^"\']+)["\']')
_SOURCE_ATTR_PAT = re.compile(r'source=["\']([^"\']+)["\']')
_REF_PAT         = re.compile(r"\[([A-Za-z]?\d+|case)\]", re.IGNORECASE)


def parse_block_sequence(text: str) -> List[Dict[str, Any]]:
    """Parse all action blocks in order of appearance.
    Returns list of {"type": str, "content": str, "start": int, "end": int}.
    For search blocks, also includes "tool_name".
    For evidence blocks, also includes "items": [{"ref_id": ..., "source": ...}].
    """
    blocks = []
    # <think> and <analyze> both map to the "think" type
    for m in _THINK_PAT.finditer(text):
        blocks.append({"type": "think", "content": m.group(1).strip(),
                       "start": m.start(), "end": m.end()})
    for m in _ANALYZE_PAT.finditer(text):
        # Only add if not already captured by <think> at overlapping position
        already = any(b["start"] <= m.start() and b["end"] >= m.end()
                      for b in blocks if b["type"] == "think")
        if not already:
            blocks.append({"type": "think", "content": m.group(1).strip(),
                           "start": m.start(), "end": m.end()})
    for m in _REASONING_PAT.finditer(text):
        blocks.append({"type": "reasoning", "content": m.group(1).strip(),
                       "start": m.start(), "end": m.end()})
    for m in _EVIDENCE_PAT.finditer(text):
        body = m.group(1)
        items = []
        for item_m in _ITEM_PAT.finditer(body):
            item_attrs = item_m.group(1)
            rid_m = _REF_ID_ATTR_PAT.search(item_attrs)
            src_m = _SOURCE_ATTR_PAT.search(item_attrs)
            if rid_m:
                items.append({"ref_id": rid_m.group(1),
                              "source": src_m.group(1) if src_m else ""})
        # Fallback: bracket-style refs [G1], [L1], [case]
        if not items:
            for ref_m in _REF_PAT.finditer(body):
                items.append({"ref_id": ref_m.group(1), "source": ""})
        blocks.append({"type": "evidence", "content": body.strip(),
                       "items": items, "start": m.start(), "end": m.end()})
    # Also match <cite> as evidence (training rollouts use <cite> instead of <evidence>)
    for m in _CITE_PAT.finditer(text):
        body = m.group(1)
        items = []
        for ref_m in _REF_PAT.finditer(body):
            items.append({"ref_id": ref_m.group(1), "source": ""})
        # Only add if not already captured by _EVIDENCE_PAT at same position
        already_captured = any(
            b["start"] <= m.start() and b["end"] >= m.end()
            for b in blocks if b["type"] == "evidence"
        )
        if not already_captured:
            blocks.append({"type": "evidence", "content": body.strip(),
                           "items": items, "start": m.start(), "end": m.end()})
    for m in _ANSWER_PAT.finditer(text):
        blocks.append({"type": "answer", "content": m.group(1).strip(),
                       "start": m.start(), "end": m.end()})
    for m in _SEARCH_PAT.finditer(text):
        blocks.append({"type": "search", "tool_name": (m.group(1) or "").strip(),
                       "content": (m.group(2) or "").strip(),
                       "start": m.start(), "end": m.end()})
    for m in _TOOL_CALL_PAT.finditer(text):
        blocks.append({"type": "tool_call", "content": m.group(1).strip(),
                       "start": m.start(), "end": m.end()})
    blocks.sort(key=lambda b: b["start"])
    return blocks


def extract_reasoning_cite_pairs(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract paired <reasoning>...<evidence> blocks by document order.
    Each reasoning is paired with the next evidence block that follows it.
    Returns pairs with keys: reasoning_text, cite_text, ref_ids, plus block
    indices and visible_search_count when available. The visible_search_count is
    the number of tool searches whose evidence had been inserted into context
    before the model generated this statement; the reward uses it to reject
    citations to evidence that was only retrieved later.
    """
    pairs = []
    reasoning_queue = []
    for idx, b in enumerate(blocks):
        if b["type"] == "reasoning":
            reasoning_queue.append((idx, b))
        elif b["type"] == "evidence" and reasoning_queue:
            r_idx, r = reasoning_queue.pop(0)
            ref_ids = [item["ref_id"] for item in b.get("items", [])]
            if not ref_ids:
                ref_ids = _REF_PAT.findall(b["content"])
            pairs.append({
                "reasoning_text": r["content"],
                "cite_text":      b["content"],
                "ref_ids":        ref_ids,
                "reasoning_block_index": r_idx,
                "evidence_block_index": idx,
                "visible_search_count": r.get(
                    "visible_search_count", b.get("visible_search_count")),
                "reasoning_turn": r.get("turn"),
                "evidence_turn": b.get("turn"),
            })
    # Unpaired reasonings (no evidence after them)
    for r_idx, r in reasoning_queue:
        pairs.append({
            "reasoning_text": r["content"],
            "cite_text":      "",
            "ref_ids":        [],
            "reasoning_block_index": r_idx,
            "evidence_block_index": None,
            "visible_search_count": r.get("visible_search_count"),
            "reasoning_turn": r.get("turn"),
            "evidence_turn": None,
        })
    return pairs


def extract_search_queries(blocks: List[Dict[str, Any]]) -> List[str]:
    return [b["content"] for b in blocks if b["type"] == "search"]


def extract_answer(blocks: List[Dict[str, Any]]) -> Optional[str]:
    for b in blocks:
        if b["type"] == "answer":
            return b["content"]
    return None


# ============================================================================
# Agent Data
# ============================================================================

class AgentData:
    def __init__(self, messages, metrics, request_id, tools_kwargs=None, **extra):
        self.messages: List[Dict[str, str]]   = messages
        self.metrics: Dict[str, Any]          = metrics
        self.request_id: str                  = request_id
        self.tools_kwargs: Dict[str, Any]     = tools_kwargs or {}

        # Token tracking (as in verl's tool agent loop)
        self.prompt_ids: List[int]            = []
        self.base_prompt_ids: List[int]       = []
        self.current_prompt_ids: List[int]    = []
        self.trajectory_ids: List[int]        = []
        self.response_mask: List[int]         = []
        self.response_logprobs: Optional[List[float]] = None

        # Extra fields for reward function
        self.extra_fields: Dict[str, Any]     = {}

        # Ground truth
        self.ground_truth: Dict[str, Any]     = extra.get("ground_truth", {})

        # Trace state — accumulated across all turns
        self.all_blocks: List[Dict[str, Any]] = []  # All parsed blocks in order
        self.retrieved_evidence: List[Dict[str, Any]] = []  # Evidence from each search
        self.last_search_items: List[Dict[str, Any]] = []   # structured items of the last search (provenance)
        self.last_search_graph: Dict[str, Any] = {}          # structured evidence graph of the last search
        self.search_count: int                = 0
        self.current_turn: int                = 0

        # Pending search query (set during GENERATING, executed during SEARCHING)
        self.pending_search_query: Optional[str] = None
        # Last generated text (for injecting as assistant message during search)
        self.last_gen_text: str = ""


# ============================================================================
# System Prompt
# ============================================================================

# The one system prompt, defined in pvigil.agent.prompts and md5-guarded there
# against the prompt the SFT data was built with. It is imported rather than
# written here on purpose: this file used to carry its own copy, the two drifted,
# and the policy was rolled out on a prompt it had not been trained on. A single
# definition is what keeps the SFT builder, the trainer, the evaluator and this
# loop on the same format.
from .prompts import SYSTEM_PROMPT as DEFAULT_SYSTEM_PROMPT  # noqa: E402
print(f"[pvigil.agent.loop] system prompt <- pvigil.agent.prompts "
      f"({len(DEFAULT_SYSTEM_PROMPT)} chars)", file=sys.stderr)


# ============================================================================
# Blocklist for entity extraction
# ============================================================================

_TERMS_BLOCKLIST = {
    "a", "an", "and", "answer", "assessment", "best", "case", "considering",
    "correct", "day", "described", "determine", "documentation", "drug",
    "evaluation", "event", "exposure", "first", "for", "home", "how", "include",
    "includes", "including", "information", "last", "loss", "medical", "most",
    "occurred", "old", "option", "outcome", "patient", "pharmacovigilance",
    "possible", "proceed", "question", "recovery", "reflects", "regarding",
    "report", "reporter", "response", "safety", "should", "single", "site",
    "task", "terminologies", "text", "that", "the", "their", "therefore",
    "this", "treated", "what", "which", "with", "without", "year", "years",
}


# ============================================================================
# Main Agent Loop
# ============================================================================

@register("pvigil")
class PVigilAgentLoop(AgentLoopBase):

    def __init__(
        self,
        trainer_config: DictConfigWrap,
        server_manager: AsyncLLMServerManager,
        tokenizer: AutoTokenizer,
        processor: AutoProcessor,
        **kwargs,
    ):
        super().__init__(trainer_config, server_manager, tokenizer, processor, **kwargs)
        config = trainer_config.config
        mt = config.actor_rollout_ref.rollout.multi_turn

        self.max_assistant_turns = mt.max_assistant_turns
        self.max_tool_response_length = mt.max_tool_response_length

        # the hermes <tool_call> format is used with ToolParser.
        # All 5 virtual tools are exposed to model; all route to query_actions internally.
        tool_config = getattr(mt, "tool_config_path", None)
        tool_list = initialize_tools_from_config(tool_config) if tool_config else []
        self.tools = {t.name: t for t in tool_list}
        # Extract JSON schemas for apply_chat_template (hermes format)
        self.tool_schemas = [t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in tool_list]

        # Derive VALID_TOOLS from the tool config rather than hard-coding it.
        #
        # This used to be a fixed whitelist of nine names. _parse_search_content
        # scored any name outside it as __invalid_tool__, so adding a tool to the
        # config was silently useless: the model only ever saw "(Unknown tool
        # ...)". The set lives on the class because classmethods read it through
        # cls.VALID_TOOLS; updating the class attribute is enough.
        if tool_list:
            _cfg_names = {t.name for t in tool_list}
            _new = _cfg_names - set(type(self).VALID_TOOLS)
            type(self).VALID_TOOLS = set(type(self).VALID_TOOLS) | _cfg_names
            if _new:
                logger.warning("VALID_TOOLS += %d name(s) from the tool config: %s",
                               len(_new), sorted(_new)[:8])

        # Optional: expose only Tool_RAG in the initial prompt, and let the model
        # fetch the rest of the tool schemas on demand.
        self._toolrag_on = os.environ.get("PVIGIL_TOOLRAG", "0") == "1"
        if self._toolrag_on:
            _init = [x.strip() for x in os.environ.get("PVIGIL_TOOLRAG_INIT", "Tool_RAG").split(",")
                     if x.strip()]
            _keep = [sc for sc in self.tool_schemas
                     if sc.get("function", {}).get("name") in _init]
            if not _keep:
                logger.error("PVIGIL_TOOLRAG=1 but the tool config has no %s; "
                             "exposing all tools instead", _init)
            else:
                _n_all = len(self.tool_schemas)
                self.tool_schemas = _keep
                logger.warning("ToolRAG on: the initial prompt exposes %d/%d tools "
                               "(%s); the other %d stay callable by name",
                               len(_keep), _n_all, _init, _n_all - len(_keep))
        self.tool_parser = ToolParser.get_tool_parser(mt.format, self.tokenizer)

        self.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        self.response_length = config.actor_rollout_ref.rollout.response_length

        self.max_search_rounds = int(getattr(mt, "max_search_rounds", MAX_SEARCH_ROUNDS))
        self.retrieve_max_retries = int(getattr(mt, "retrieve_evidence_max_retries", 3))

        self.custom_system_prompt = self._load_system_prompt(config)
        self.loop = asyncio.get_event_loop()
        self._retrieval_cache: Dict[str, Any] = {}
        self._shared_cache = _get_or_create_shared_cache()

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

    def _load_system_prompt(self, config):
        try:
            mt = config.actor_rollout_ref.rollout.multi_turn
            prompt = getattr(mt, "custom_system_prompt", None)
            if not prompt:
                data = OmegaConf.to_container(mt, resolve=True)
                prompt = data.get("custom_system_prompt") if isinstance(data, dict) else None
            if prompt:
                return prompt
        except Exception:
            pass
        return DEFAULT_SYSTEM_PROMPT

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        raw_prompt = kwargs["raw_prompt"]
        # raw_prompt may be a JSON string (from parquet) or a list of dicts
        if isinstance(raw_prompt, str):
            raw_prompt = json.loads(raw_prompt)
        messages = self._ensure_system_prompt(list(raw_prompt))
        request_id = uuid4().hex
        extra_info = kwargs.get("extra_info", {})
        if isinstance(extra_info, str):
            try:
                extra_info = json.loads(extra_info)
            except (json.JSONDecodeError, TypeError):
                extra_info = {}
        if not isinstance(extra_info, dict):
            extra_info = {}

        reward_model = kwargs.get("reward_model") or {}
        reward_ground_truth = (
            reward_model.get("ground_truth", {})
            if isinstance(reward_model, dict)
            else {}
        )
        ad = AgentData(
            messages=messages,
            metrics={},
            request_id=request_id,
            tools_kwargs=kwargs.get("tools_kwargs", {}),
            ground_truth=reward_ground_truth or extra_info.get("ground_truth", {}),
        )
        # ALIASING BUG. verl repeats a prompt rollout.n times and the repeats share ONE
        # extra_info dict object; consecutive repeats also land in the same agent worker process.
        # Further down this loop writes ei["_trace"] = {...} in place, so without a copy every
        # rollout of a question overwrites the previous one's trace and the last writer wins.
        # The failure is silent and total: every rollout of a question ends up with
        # byte-identical trace input, so the within-group variance of every
        # trace-derived reward term is zero.
        # The agent-side reward path hid this only by luck: it writes then immediately awaits
        # asyncio.to_thread(compute_score, extra_info=ei), and that await yields the event loop,
        # so a sibling rollout could still overwrite ei before the thread read it. Shallow copy is
        # enough -- the trace is assigned as a new key, not mutated inside a nested structure.
        ad.extra_fields["_extra_info"] = dict(extra_info) if isinstance(extra_info, dict) else extra_info

        # State machine
        state = AgentState.PENDING
        while state != AgentState.TERMINATED:
            if state == AgentState.PENDING:
                state = await self._handle_pending(ad, sampling_params)
            elif state == AgentState.GENERATING:
                state = await self._handle_generating(ad, sampling_params)
            elif state == AgentState.SEARCHING:
                state = await self._handle_searching(ad)
            else:
                state = AgentState.TERMINATED

        # Build output (as in verl's tool agent loop)
        full_ids = ad.prompt_ids
        response_mask = ad.response_mask
        response_ids = full_ids[-len(response_mask):] if response_mask else []
        prompt_ids = full_ids[:len(full_ids) - len(response_mask)] if response_mask else full_ids
        prompt_ids = self._ensure_prompt_ids_nonempty(prompt_ids)

        # Store trace for reward function
        blocks = ad.all_blocks
        rc_pairs = extract_reasoning_cite_pairs(blocks)
        answer_text = extract_answer(blocks)

        ei = ad.extra_fields.get("_extra_info")
        if ei is not None and isinstance(ei, dict):
            ei["made_tool_call"] = 1.0 if ad.search_count > 0 else 0.0
            ei["question"] = self._get_clean_question(ad) or ""
            ei["_trace"] = {
                "blocks": blocks,
                "reasoning_cite_pairs": rc_pairs,
                "answer_output": answer_text,
                "retrieved_evidence": ad.retrieved_evidence,
                "search_count": ad.search_count,
                "case_narrative": self._extract_case_narrative(ad),
                "ground_truth": ad.ground_truth,
            }

        # Agent loops execute in Ray workers, so mutating the input extra_info does
        # not update the driver's original batch. Compute the trace-dependent reward
        # here and return it through VERL's supported reward_score channel.
        import os as _os, importlib as _il, sys as _sys
        _rmod = _os.getenv("PVIGIL_AGENT_REWARD_MODULE", "pvigil.reward.reward")   # was hardcoded an older reward module (silent-divergence bug: config's custom_reward_function was dead). Now env-selectable + logged so the ACTIVE reward is always visible.
        _pv_compute = _il.import_module(_rmod).compute_score
        if not globals().get("_PV_REWARD_LOGGED"):
            print("[PV_AGENT_REWARD] active reward module = " + _rmod, file=_sys.stderr, flush=True)
            globals()["_PV_REWARD_LOGGED"] = True

        # PVIGIL_DRIVER_REWARD=1 hands reward computation to the DRIVER instead of doing
        # it here. Why: a reward term is only usable by GRPO if it varies across a
        # question's rollouts -- one that scores identically adds the same constant to
        # every member and cancels exactly in the group-centred advantage. Telling
        # the two apart needs all G rollouts at once, which this Ray worker never sees.
        #
        # The comment above is right that mutating the input extra_info does not reach the
        # driver -- but extra_fields DOES: agent_loop.py:778-785 copies every extra_fields key
        # into the driver's non_tensor_batch. So the trace travels back under the "extra_info"
        # key, and leaving reward_score=None stops _postprocess from setting rm_scores
        # (agent_loop.py:753), which is what makes ray_trainer fall back to reward_fn --
        # i.e. the BatchRewardManager, which does get the whole batch.
        #
        # Default OFF: unset, this path is byte-identical to before.
        _driver_reward = _os.getenv("PVIGIL_DRIVER_REWARD", "0") == "1"
        if _driver_reward:
            output = AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids[:self.response_length],
                response_mask=response_mask[:self.response_length],
                response_logprobs=(
                    ad.response_logprobs[:self.response_length]
                    if ad.response_logprobs else None
                ),
                num_turns=ad.current_turn,
                metrics=ad.metrics,
                extra_fields=ad.extra_fields,
                reward_score=None,          # -> no rm_scores -> driver's reward_fn runs
            )
            # MUST be a key the driver's batch does not already carry. agent_loop._postprocess
            # copies every extra_fields key into non_tensor_batch, and that dict is then
            # union()'d with the original batch -- union_numpy_dict asserts _deep_equal on any
            # overlapping key, so reusing "extra_info" (the obvious choice, and what
            # BatchRewardManager reads) crashes the step with an AssertionError in
            # dapo_ray_trainer.fit. The PVGroupRewardManager reads this key instead.
            output.extra_fields["pv_extra"] = ei if isinstance(ei, dict) else {}
            if not globals().get("_PV_DRIVER_REWARD_LOGGED"):
                print("[PV_AGENT_REWARD] PVIGIL_DRIVER_REWARD=1 -> reward computed in the DRIVER "
                      "(reward_score=None, trace shipped via extra_fields['extra_info'])",
                      file=_sys.stderr, flush=True)
                globals()["_PV_DRIVER_REWARD_LOGGED"] = True
            return output

        reward_result = await asyncio.to_thread(
            _pv_compute,
            data_source=self._get_data_source(ad) or str(kwargs.get("data_source") or ""),
            solution_str=answer_text or "",
            ground_truth=ad.ground_truth,
            extra_info=ei if isinstance(ei, dict) else {},
        )

        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[:self.response_length],
            response_mask=response_mask[:self.response_length],
            response_logprobs=(
                ad.response_logprobs[:self.response_length]
                if ad.response_logprobs else None
            ),
            num_turns=ad.current_turn,
            metrics=ad.metrics,
            extra_fields=ad.extra_fields,
            reward_score=float(reward_result["score"]),
        )
        output.extra_fields["reward_extra_info"] = reward_result
        return output

    # ------------------------------------------------------------------
    # State: PENDING → encode initial prompt
    # ------------------------------------------------------------------

    async def _handle_pending(self, ad: AgentData, sampling_params) -> AgentState:
        prompt_ids = await self.apply_chat_template(
            ad.messages, tools=self.tool_schemas,
        )
        if len(prompt_ids) > self.prompt_length:
            prompt_ids = prompt_ids[:self.prompt_length]
        prompt_ids = self._ensure_prompt_ids_nonempty(prompt_ids)
        ad.base_prompt_ids = ad.current_prompt_ids = ad.prompt_ids = list(prompt_ids)
        return AgentState.GENERATING

    # ------------------------------------------------------------------
    # State: GENERATING → model generates text, we parse for actions
    # ------------------------------------------------------------------

    def _token_index_after_marker(self, response_ids, marker):
        """Smallest number of leading tokens whose decoded text fully contains the FIRST
        occurrence of `marker`. Returns None if the marker never appears.

        Binary search over the prefix-decode (monotonic: once the marker appears in a
        prefix it stays for all longer prefixes) -> ~log2(n) decodes, NO re-encode. Used
        to truncate at a real token boundary so response_ids and log_probs stay aligned
        (re-encoding decode(ids) can shift BPE boundaries and desync the RL importance
        ratio)."""
        if not response_ids:
            return None
        if marker not in self.tokenizer.decode(response_ids, skip_special_tokens=True):
            return None
        lo, hi = 1, len(response_ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if marker in self.tokenizer.decode(response_ids[:mid], skip_special_tokens=True):
                hi = mid
            else:
                lo = mid + 1
        return lo

    async def _handle_generating(self, ad: AgentData, sampling_params) -> AgentState:
        # Generate
        gen = await self.server_manager.generate(
            request_id=ad.request_id,
            prompt_ids=ad.prompt_ids,
            sampling_params=sampling_params,
        )
        response_ids = list(gen.token_ids) if hasattr(gen, "token_ids") else []
        text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        log_probs = getattr(gen, "log_probs", None)

        # ── Check for tool_call using ToolParser ──
        # ALWAYS truncate at first </tool_call>, even if model continued generating.
        content_text, tool_calls = await self.tool_parser.extract_tool_calls(response_ids)

        _appended_eos = False  # True iff we APPENDED a structural <|im_end|> (no real logprob -> mask=0)
        if tool_calls and ad.search_count < self.max_search_rounds:
            tc = tool_calls[0]  # Take first tool call
            # ── tool-call boundary: end the turn at </tool_call><|im_end|> (TRADITIONAL) ──
            # Standard multi-turn (verl / SFT / Qwen chat template): EVERY assistant turn ends with
            # <|im_end|>. Keep it so RL rollout, SFT, and eval share the canonical boundary (eval is
            # aligned to training, not the reverse). Token-level on the ORIGINAL ids (no re-encode ->
            # log_probs stay aligned):
            #   • clean stop  — the model already emitted </tool_call><|im_end|> -> keep the real
            #                   <|im_end|> (mask=1, its own logprob);
            #   • over-run    — the model ran past </tool_call> (or the server dropped the eos) -> cut
            #                   at </tool_call> and APPEND a structural <|im_end|> (mask=0, it was not
            #                   sampled so it must NOT enter the importance ratio).
            _EOS = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            tc_pos = text.find("</tool_call>")
            _overrun_chars = len(text[tc_pos + len("</tool_call>"):].strip()) if tc_pos >= 0 else 0  # pre-truncation
            _server_eos = (_EOS in response_ids)  # did the server return an <|im_end|> in the generation
            if tc_pos >= 0:
                k = self._token_index_after_marker(response_ids, "</tool_call>")
                if k is not None:
                    if k < len(response_ids) and response_ids[k] == _EOS:
                        # clean stop: keep </tool_call> + the model's own <|im_end|>
                        response_ids = response_ids[:k + 1]
                        if log_probs is not None:
                            log_probs = log_probs[:k + 1]
                    else:
                        # over-run / eos dropped: cut at </tool_call>, append a structural <|im_end|>
                        response_ids = response_ids[:k] + [_EOS]
                        if log_probs is not None:
                            log_probs = list(log_probs[:k]) + [0.0]
                        _appended_eos = True
                    text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            # instrumentation: fleet distribution of how the model ends a tool-call turn.
            # grep '[EOS_DIAG]': overrun_chars>0 => model ran past </tool_call> (didn't self-stop);
            # server_eos=True + appended=False => clean sampled <|im_end|> kept (verl-native case).
            if ad.search_count == 0:
                logger.warning("[EOS_DIAG] appended=%s overrun_chars=%d server_eos=%s",
                               _appended_eos, _overrun_chars, _server_eos)
            # Build pending search from parsed tool call (FunctionCall has .name and .arguments)
            tool_name = tc.name
            args = tc.arguments  # JSON string
            args_body = args if isinstance(args, str) else json.dumps(args)
            ad.pending_search_query = json.dumps({
                "_tool_name": tool_name, "_args_body": args_body,
            })

        # ── Append to trajectory ──
        # A trailing <|im_end|> we APPENDED (not sampled) gets mask=0 so it never enters the RL
        # importance ratio; a real sampled <|im_end|> keeps mask=1.
        if _appended_eos:
            ad.response_mask += [1] * (len(response_ids) - 1) + [0]
        else:
            ad.response_mask += [1] * len(response_ids)
        ad.trajectory_ids.extend(response_ids)
        ad.prompt_ids += response_ids
        if log_probs is not None:
            if ad.response_logprobs is None:
                ad.response_logprobs = []
            ad.response_logprobs.extend(log_probs)
        ad.current_turn += 1

        # ── Store generated text for _handle_searching ──
        ad.last_gen_text = text

        # ── Parse all blocks from this turn's text ──
        # Tool-call detection lives in VERL's HermesToolParser (tool_calls / ad.search_count).
        # The reward uses <evidence> blocks (semantic "facts arrived") for premature-
        # conclusion detection — no need to inject synthetic search blocks here.
        new_blocks = parse_block_sequence(text)
        for b in new_blocks:
            b["turn"] = ad.current_turn
            b["visible_search_count"] = ad.search_count
        ad.all_blocks.extend(new_blocks)

        # ── Decide next state ──

        # Check termination conditions
        if len(ad.response_mask) >= self.response_length:
            return AgentState.TERMINATED
        if self.max_assistant_turns and ad.current_turn >= self.max_assistant_turns:
            return AgentState.TERMINATED

        # If model emitted <answer>, we're done
        if extract_answer(new_blocks) is not None:
            return AgentState.TERMINATED

        # If model emitted <tool_call>, go execute it
        if ad.pending_search_query:
            return AgentState.SEARCHING

        # Model produced neither <tool_call> nor <answer>. Do NOT inject a
        # next-step nudge — SFT and eval (the rollout loop) are nudge-free, so a nudge here
        # diverges RL training from the SFT/eval distribution (same class of bug as the
        # arrow/EVIDENCE-PACK render). Terminate instead: a stalled turn earns 0 reward,
        # which is exactly the signal that teaches the model not to stall. Keeps SFT/RL/eval
        # byte-identical (none carry nudges). Mirrors the rollout loop's generate step.
        ad.messages.append({"role": "assistant", "content": text})
        return AgentState.TERMINATED

    # ------------------------------------------------------------------
    # State: SEARCHING → execute search, inject results, resume generation
    # ------------------------------------------------------------------

    async def _handle_searching(self, ad: AgentData) -> AgentState:
        query = ad.pending_search_query
        ad.pending_search_query = None

        if not query:
            return AgentState.GENERATING

        t0 = time.perf_counter()
        evidence_text = await self._execute_search(query, ad)
        ad.metrics[f"search_{ad.search_count}_ms"] = (time.perf_counter() - t0) * 1000
        ad.search_count += 1

        # Store retrieved evidence for trace (with parsed params)
        parsed_query = self._parse_search_content(query)
        tool_name = parsed_query.get("tool", "retrieve_kg")

        # Local helper tools must not enter the evidence pool.
        #
        # What the model sees is rebuilt from retrieved_evidence[-1]["items"].
        # Tool_RAG returns tool schemas and resolve_drug_name returns a drug name
        # -- neither is a record that can be cited. Letting them through the
        # normal path would turn a schema or a drug name into a ref_id, which
        # corrupts every citation and grounding metric downstream.
        #
        # So the tool's text is injected verbatim as the role=tool content, and
        # the trace keeps one entry with items=[]: enough to analyse how the
        # model used these tools, but outside the evidence pool the reward
        # scores against.
        if tool_name in ("Tool_RAG", "resolve_drug_name", "list_guideline_regions"):
            ad.retrieved_evidence.append({
                "search_id": ad.search_count, "tool": tool_name, "params": parsed_query,
                "evidence_text": "", "items": [], "evidence_graph": {},
                "_local_tool": True, "_local_response": evidence_text,
            })
            ad.last_search_items = []
            ad.last_search_graph = {}
            _msg = {"role": "tool", "content": evidence_text}
            ad.messages.append({"role": "assistant", "content": ad.last_gen_text})
            ad.messages.append(_msg)
            _ids = await self.apply_chat_template([_msg], remove_system_prompt=True)
            if len(ad.response_mask) + len(_ids) >= self.response_length:
                logger.warning("[ext] %s response too long, truncating", tool_name)
                _ids = _ids[:self.response_length - len(ad.response_mask)]
            ad.prompt_ids += _ids
            ad.current_prompt_ids = ad.prompt_ids
            ad.response_mask += [0] * len(_ids)
            if ad.response_logprobs:
                ad.response_logprobs += [0.0] * len(_ids)
            logger.warning("[ext LOCAL %d] tool=%s tokens=%d total_prompt=%d",
                           ad.search_count, tool_name, len(_ids), len(ad.prompt_ids))
            return AgentState.GENERATING

        ad.retrieved_evidence.append({
            "search_id": ad.search_count,
            "tool": tool_name,
            "params": parsed_query,
            "evidence_text": evidence_text,
            # Structured provenance (section_id / pdf_url / organization / node_id) for
            # source rendering. NOT shown to the model — evidence_text is unchanged.
            "items": list(ad.last_search_items or []),
            "evidence_graph": dict(ad.last_search_graph or {}),
        })
        ad.last_search_items = []  # reset so a cache-less/failed next search can't reuse it
        ad.last_search_graph = {}

        # model-visible tool result = Qwen-native role="tool" JSON, matching
        # the SFT teacher format AND eval (the rollout loop). Replaces the legacy "EVIDENCE
        # PACK" text with `[K-edge] A --[rel]--> B` arrows + raw CHEMBL ids + a next-step
        # nudge — NONE of which appear in SFT/eval (train/eval/SFT were mismatched).
        # Endpoint names are resolved upstream by the retriever CHEMBL->name fix. The
        # structured trace (retrieved_evidence, appended above) is UNCHANGED — reward reads it.
        _ev = ad.retrieved_evidence[-1] if ad.retrieved_evidence else {}
        # the model-visible results were built from `last_search_items`,
        # which `_provenance_items` slims by DROPPING the full text (text is kept ONLY in
        # evidence_text, for the reward). The model then sees "text": "" while the
        # reward scores the full evidence_text -- it answers from the title and ref_id
        # alone while being scored as though it had read the record. Restore the
        # model-visible text from evidence_text (per ref_id) so the
        # model, the reward, and SFT all see the SAME content. JSON schema is unchanged.
        # Model-visible results = clean standard JSON: only non-empty fields, metadata as keys,
        # `text` = clean content. _text_by_ref is a legacy fallback for items lacking `text`.
        _text_by_ref = {m.group(1): ln.strip()
                        for ln in (_ev.get("evidence_text", "") or "").split("\n")
                        if (m := re.match(r"\s*\[([^\]]+)\]", ln)) and ln.strip()}
        # Internal item field names are left UNCHANGED upstream (ref_id generation depends on
        # `title` etc.); we only rename for clarity here, per source:
        #   guideline: guideline_name -> "guideline", title -> "section"
        #   kg:        title -> "entity"
        #   meddra:    title dropped (it is identical to the PT key)
        _RENAME = {"guideline": {"guideline_name": "guideline", "title": "section"},
                   "kg":        {"title": "entity"},
                   "meddra":    {"title": None}}
        _META = ("guideline_name", "title", "section", "PT", "HLT", "HLGT", "SOC",
                 "drug", "event", "entity_type", "organization",
                 # The publication year is shown, not filtered on. Showing it
                 # lets the model prefer the newer of two conflicting national
                 # guidelines; a min_year filter would instead hide documents
                 # that are old but still authoritative, such as ICH E2A (1994).
                 "year")
        def _clean_result(it):
            rn = _RENAME.get(it.get("source"), {})
            r = {"ref_id": it.get("ref_id", ""), "source": it.get("source", "")}
            for k in _META:
                nk = rn.get(k, k)
                if nk and it.get(k):
                    r[nk] = it[k]
            text = it.get("text") or _text_by_ref.get(r["ref_id"], "")
            if text:
                r["text"] = text
            if it.get("pdf_url"):
                r["url"] = it["pdf_url"]
            return r
        _results = [_clean_result(it) for it in _ev.get("items", []) or []]
        # KG relations live in evidence_graph (not items): verbalize each non-structural
        # edge into a clinical sentence and add it as a source="kg" result (as in SFT).
        try:
            from .kg_text import verbalize_kg_edge as _vke
        except Exception:
            _vke = None
        if _vke is not None:
            _STRUCTURAL_REL = {"has_section", "has_label_section", "same_drug",
                               "contains_guideline", "has_guideline"}
            _seen_edges = set()
            for e in (_ev.get("evidence_graph", {}) or {}).get("edges", []):
                rel = (e.get("relation") or "").strip()
                if not rel or rel.lower() in _STRUCTURAL_REL:
                    continue
                s = e.get("source_name") or e.get("source", "")
                t = e.get("target_name") or e.get("target", "")
                if not (s and t) or (s, rel, t) in _seen_edges:
                    continue
                _seen_edges.add((s, rel, t))
                _txt = _vke(s, rel, t)
                if not _txt:  # "" => opaque endpoint that couldn't be resolved — skip
                    continue
                _results.append({"ref_id": "K-edge", "source": "kg", "text": _txt})
        # store the SAME clean per-piece results the model sees
        # ({ref_id, source, text} each) into the trace, so the reward scores clean per-ref evidence
        # instead of the legacy {search_id(number), whole-search evidence_text, items(no text)} — the
        # latter forked NUMBERED ALIASES of named refs (search_id fallback) that the per-evidence judge
        # scored separately from their named twins (conflicting verdicts) and that citations
        # could never match. clean_items is the authoritative per-ref pool for the reward.
        _ev["clean_items"] = [dict(r) for r in _results]
        search_result_msg = {
            "role": "tool",
            "content": json.dumps({"results": _results}, ensure_ascii=False),
        }
        ad.messages.append({"role": "assistant", "content": ad.last_gen_text})
        ad.messages.append(search_result_msg)

        # Encode ONLY the new messages incrementally (not re-encoding entire history).
        # As in verl's tool agent loop.
        result_ids = await self.apply_chat_template(
            [search_result_msg], remove_system_prompt=True,
        )

        # Check token budget
        if len(ad.response_mask) + len(result_ids) >= self.response_length:
            logger.warning("[AGENT] search result too long, truncating")
            result_ids = result_ids[:self.response_length - len(ad.response_mask)]

        # Append with mask=0 (search results don't get gradients)
        ad.prompt_ids += result_ids
        ad.current_prompt_ids = ad.prompt_ids
        ad.response_mask += [0] * len(result_ids)
        if ad.response_logprobs:
            ad.response_logprobs += [0.0] * len(result_ids)

        logger.warning(
            "[SEARCH %d] query='%s' result_tokens=%d total_prompt=%d",
            ad.search_count, query[:80], len(result_ids), len(ad.prompt_ids),
        )
        return AgentState.GENERATING

    # ------------------------------------------------------------------
    # Search execution
    # ------------------------------------------------------------------

    VALID_TOOLS = {
        # compatibility aliases for earlier tool names
        "retrieve_drug_label", "retrieve_guideline", "retrieve_kg",
        "retrieve_faers", "retrieve_meddra",
        # the nine query actions
        "search_pv_guideline", "search_clinical_guideline",
        "search_drug_label", "lookup_drug_pharmacology",
        "search_drug_adverse_effects", "search_drug_interactions",
        "search_drug_class_safety",
        "search_faers_signal", "lookup_meddra_code",
    }

    # A model will call a tool by a name that is not in VALID_TOOLS: a near miss of
    # a real name, spelled a few dozen different ways. Each one burns a turn on an
    # "(Unknown tool ...)" string and carries no penalty. `search_meddra_code` and
    # the SFT builder already normalised that exact name when the SFT data
    # was built -- so the model learned it in SFT and RL had no route for it. Ambiguous
    # junk (search_da, printf, summarize, ...) is deliberately left invalid.
    TOOL_ALIASES = {
        "search_drug_pharmacology": "lookup_drug_pharmacology",
        "search_drug_interaction": "search_drug_interactions",
        "search_drug_safety_in_pregnancy": "search_drug_label",
        # MedDRA (197 + 8)
        "search_meddra_code": "lookup_meddra_code",
        "search_meddra": "lookup_meddra_code",
        "look_up_meddra_code": "lookup_meddra_code",
        "lookip_meddra_code": "lookup_meddra_code",
        "lookup_medra_code": "lookup_meddra_code",
        "lookup_meddro_code": "lookup_meddra_code",
        # PV guideline (37 + 17 + 5 + ...)
        "search_pharmacovilance": "search_pv_guideline",
        "search_pharmacovigilance": "search_pv_guideline",
        "search_pv_guidine": "search_pv_guideline",
        "search_pu_guideline": "search_pv_guideline",
        "search_iv_guideline": "search_pv_guideline",
        "search_guideline": "search_pv_guideline",
        "search_search_pv_guideline": "search_pv_guideline",
        "search_health_authority_guideline": "search_pv_guideline",
        # clinical guideline
        "search_clinical_guidine": "search_clinical_guideline",
        "search_clinial_guideline": "search_clinical_guideline",
        "search_clinicial_guideline": "search_clinical_guideline",
        "search_clinicl_guideline": "search_clinical_guideline",
        "search_clinial_practice_guideline": "search_clinical_guideline",
        # drug label
        "lookup_drug_label": "search_drug_label",
        "search_fda_pmda_drug_label": "search_drug_label",
        # adverse effects / pharmacology / class
        "lookup_drug_adverse_effects": "search_drug_adverse_effects",
        "search_pharmacology": "lookup_drug_pharmacology",
        "lookup_drug_class_safety": "search_drug_class_safety",
        # interactions
        "search_drug_drug_interactions": "search_drug_interactions",
        "search_drug_pair_interactions": "search_drug_interactions",
        "search_search_drug_interactions": "search_drug_interactions",
        # faers
        "search_faaer_signal": "search_faers_signal",
    }

    @classmethod
    def _parse_search_content(cls, raw: str) -> Dict[str, Any]:
        """Parse tool call content from pending_search_query.
        Format: {"_tool_name": "retrieve_drug_label", "_args_body": '{"drug": "..."}'}
        Routes virtual tool names to query_actions with appropriate args.
        """
        raw = raw.strip()
        try:
            wrapper = json.loads(raw)
            if not isinstance(wrapper, dict):
                return {"tool": "retrieve_kg", "entity": raw}
            tool_name = wrapper.get("_tool_name", "")
            args_body = wrapper.get("_args_body", "")
        except (json.JSONDecodeError, TypeError):
            return {"tool": "retrieve_kg", "entity": raw}

        try:
            parsed_args = json.loads(args_body) if args_body else {}
            args = parsed_args if isinstance(parsed_args, dict) else {"query": str(parsed_args)}
        except (json.JSONDecodeError, TypeError):
            args = {}

        canonical_tool = cls.TOOL_ALIASES.get(tool_name, tool_name)
        if canonical_tool not in cls.VALID_TOOLS:
            # Case/separator drift only (searchDrugAdverseEffects, lookUpMeddraCode). This is an
            # EXACT match after stripping non-alphanumerics, so it cannot mis-route a genuinely
            # different intent. Edit-distance matching is deliberately not used: the
            # names it would have to resolve are invented concepts, not typos.
            _canon = re.sub(r"[^a-z0-9]", "", str(tool_name).lower())
            for _v in cls.VALID_TOOLS:
                if re.sub(r"[^a-z0-9]", "", _v.lower()) == _canon:
                    canonical_tool = _v
                    break
        if canonical_tool in cls.VALID_TOOLS:
            args["tool"] = canonical_tool
            if tool_name == "search_drug_safety_in_pregnancy":
                args.setdefault("section", "pregnancy")
        else:
            args["tool"] = "__invalid_tool__"
            args["invalid_tool_name"] = str(tool_name or "<missing>")

        return args

    # Fields carried from each tool item into the trace. now keeps `text` + the
    # structured metadata keys, so the reward pool runs on it["text"] (no bracket-regex) and
    # the model sees clean per-item JSON.
    _PROV_FIELDS = ("ref_id", "source", "title", "text", "organization", "pdf_url",
                    "section_id", "guideline_id", "guideline_name", "section_path",
                    "node_id", "node_name", "PT", "HLT", "HLGT", "SOC",
                    "drug", "section", "event", "entity_type",
                    # Guideline publication year. It used to be dropped here,
                    # which left the model unable to judge how current a
                    # recommendation was.
                    "year")

    @classmethod
    def _provenance_items(cls, items):
        return [{k: it[k] for k in cls._PROV_FIELDS if k in it} for it in (items or [])]

    @staticmethod
    def _unpack_cache(v):
        """Cache value is {'text','prov','graph'} (new) or a bare str (legacy)."""
        if isinstance(v, dict) and "text" in v:
            return v["text"], v.get("prov", []), v.get("graph", {})
        return v, [], {}

    async def _execute_search(self, raw_search: str, ad: AgentData) -> str:
        """Dispatch a query action to its PVAtlasQueryTool instance.

        `parsed` is the action's own argument dict (drug/query/term/concomitant_drug/...)
        emitted by the model and extracted by _parse_search_content. We pick the
        tool instance whose self.name matches tool_name, then pass `parsed` as
        params — PVAtlasQueryTool.execute reads those keys directly and
        routes internally via self.name.
        """
        parsed = self._parse_search_content(raw_search)
        tool_name = parsed["tool"]
        if tool_name == "__invalid_tool__":
            invalid_name = parsed.get("invalid_tool_name", "<missing>")
            valid_names = ", ".join(sorted(self.VALID_TOOLS))
            return f"(Unknown tool '{invalid_name}'. Use one of: {valid_names})"
        cache_key = json.dumps(parsed, sort_keys=True, default=str).lower()

        # ── Cache check ──
        if cache_key in self._retrieval_cache:
            ad.metrics[f"search_{ad.search_count}_cache"] = 1.0
            text, prov, graph = self._unpack_cache(self._retrieval_cache[cache_key])
            ad.last_search_items = prov
            ad.last_search_graph = graph
            return text
        if self._shared_cache is not None:
            try:
                cached = await self._shared_cache.get.remote(cache_key)
                if cached is not None:
                    self._retrieval_cache[cache_key] = cached
                    ad.metrics[f"search_{ad.search_count}_cache"] = 1.0
                    text, prov, graph = self._unpack_cache(cached)
                    ad.last_search_items = prov
                    ad.last_search_graph = graph
                    return text
            except Exception:
                pass
        ad.metrics[f"search_{ad.search_count}_cache"] = 0.0

        # Strip the internal "tool" key before passing to execute().
        # Inject region if the caller/model didn't supply one.
        exec_params = {k: v for k, v in parsed.items() if k != "tool"}
        # Inject a real jurisdiction only, never the literal "GLOBAL".
        #
        # _infer_region returns "GLOBAL" when none of its keywords match, and the
        # retriever treats ""/ALL/GLOBAL as "no filter". Passing it through
        # therefore meant the region filter never ran, while the logs showed a
        # region on every call. When inference fails, pass nothing and let the
        # tool see None.
        _inferred = self._infer_region(ad)
        if _inferred and _inferred.upper() not in ("GLOBAL", "ALL", ""):
            exec_params.setdefault("region", _inferred)

        # The date of the case. Unlike region, this is never a model argument:
        # it is a rule of the episode, so it is set here and overwrites
        # anything a model might have written.
        _case_date = self._infer_case_date(ad)
        if _case_date:
            exec_params["as_of_date"] = _case_date


        logger.warning(
            "[SEARCH] tool=%s params=%s",
            tool_name, {k: v for k, v in exec_params.items() if v},
        )

        # ── Execute ──
        if not self.tools:
            return "(No retrieval tool available)"

        # Pick the tool instance whose self.name matches tool_name, so
        # PVAtlasQueryTool.execute dispatches via self.name correctly.
        # Legacy fallback kept in case tool_name is absent from self.tools.
        tool = self.tools.get(tool_name) or self.tools.get("query_actions") or next(iter(self.tools.values()))

        for attempt in range(self.retrieve_max_retries):
            try:
                instance_id, _ = await tool.create()
                tool_response, _, _ = await tool.execute(instance_id, exec_params)
                raw_text = tool_response.text or str(tool_response)

                # Try to parse structured evidence pack
                n_items = 0
                try:
                    response_data = json.loads(raw_text)
                    if isinstance(response_data, dict) and "evidence_pack" in response_data:
                        ep = response_data["evidence_pack"]
                        result = self._format_evidence_pack(ep)
                        if isinstance(ep, dict):
                            n_items = len(ep.get("items", []))
                            # Stash structured provenance so the trace can carry
                            # section_id / pdf_url / organization WITHOUT polluting the
                            # model-visible evidence_text. Consumed in _handle_searching.
                            ad.last_search_items = self._provenance_items(ep.get("items", []))
                            ad.last_search_graph = response_data.get("evidence_graph", {}) or {}
                    elif isinstance(response_data, dict):
                        result = raw_text[:self.max_tool_response_length]
                        n_items = len(response_data.get("items", []))
                    else:
                        result = raw_text[:self.max_tool_response_length]
                except (json.JSONDecodeError, TypeError):
                    result = raw_text[:self.max_tool_response_length]

                # Cache only when we actually retrieved evidence.
                # Empty responses (tool-level "miss") must not poison the shared cache —
                # else every subsequent same-key call returns nothing and the model
                # can never learn to retrieve.
                if n_items > 0:
                    cache_val = {
                        "text": result,
                        "prov": ad.last_search_items,
                        "graph": ad.last_search_graph,
                    }
                    self._retrieval_cache[cache_key] = cache_val
                    if self._shared_cache is not None:
                        try:
                            self._shared_cache.set.remote(cache_key, cache_val)
                        except Exception:
                            pass
                return result

            except Exception as exc:
                if attempt < self.retrieve_max_retries - 1:
                    logger.warning("[AGENT] search attempt %d failed: %s", attempt + 1, exc)
                    await asyncio.sleep(2 ** attempt)
                else:
                    logger.warning("[AGENT] search failed after retries: %s", exc)
                    return f"(Search failed: {exc})"

        return "(Search failed)"


    # ------------------------------------------------------------------
    # Evidence formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _format_evidence_pack(ep: Dict[str, Any]) -> str:
        """Format structured evidence pack into readable text with ref_ids.
        Includes node_id when available (used by reward for graph coherence).
        """
        if not ep:
            return "(Empty evidence)"
        if isinstance(ep, str):
            return ep
        lines = []
        for item in ep.get("items", []):
            rid = item.get("ref_id", "")
            src = item.get("source", "")
            title = item.get("title", "")
            # The per-evidence-item cap is env-tunable. A cap calibrated against short
            # drug-label snippets silently discards most of a real guideline section,
            # which is longer; see PVIGIL_EVIDENCE_ITEM_CHARS.
            text = (item.get("text") or "")[:_EVIDENCE_ITEM_CHARS]
            parts = [f"[{rid}] ({src})"]
            # Include node_id for graph coherence in reward
            if item.get("node_id"):
                parts.append(f"node_id: {item['node_id']}")
            if item.get("node_name"):
                parts.append(f"node_name: {item['node_name']}")
            if item.get("section"):
                parts.append(f"section: {item['section']}")
            if title:
                parts.append(f"title: {title}")
            if text:
                parts.append(text)
            lines.append(" | ".join(parts))
        # Render KG edges (relations/triples). The tool passes them through in
        # ep["evidence_graph"]["edges"], but they were previously dropped here —
        # so the model never saw KG relations at deploy/RL time despite SFT data
        # containing them ([K-edge] (kg) | src --[rel]--> tgt). This restores
        # train/deploy parity (format matches generate_questions_with_evidence.py).
        # Structural edges the tool adds for evidence_graph metadata (guideline/label
        # node -> its sections, drug_label<->KG drug). NOT real KG knowledge, and they
        # outnumber the real edges, so they are not shown to the model as [K-edge].
        _STRUCTURAL_REL = {"has_section", "has_label_section", "same_drug",
                           "contains_guideline", "has_guideline"}
        _seen_edges = set()
        for e in (ep.get("evidence_graph", {}) or {}).get("edges", []):
            rel = e.get("relation", "")
            if not rel or rel.strip().lower() in _STRUCTURAL_REL:
                continue
            # Prefer human-readable names (resolved by the tool); fall back to IDs.
            src = e.get("source_name") or e.get("source", "")
            tgt = e.get("target_name") or e.get("target", "")
            if not (src and tgt):
                continue
            key = (src, rel, tgt)
            if key in _seen_edges:
                continue
            _seen_edges.add(key)
            lines.append(f"[K-edge] (kg) | {src} --[{rel}]--> {tgt}")
            if len(_seen_edges) >= 15:  # cap to avoid prompt bloat (matches SFT [:15])
                break
        return "\n".join(lines) if lines else str(ep)[:2000]

    @staticmethod
    def _format_search_result(evidence_text: str, search_id: int) -> str:
        """Wrap evidence text with a search header. Preserve item-level ref_ids from server."""
        return f"--- Search #{search_id} results ---\n{evidence_text}"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ensure_prompt_ids_nonempty(self, prompt_ids: List[int]) -> List[int]:
        if prompt_ids:
            return prompt_ids
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        return [pad]

    def _ensure_system_prompt(self, messages):
        if any(m.get("role") == "system" for m in messages):
            for i, m in enumerate(messages):
                if m.get("role") == "system":
                    messages[i] = {"role": "system", "content": self.custom_system_prompt}
                    break
        else:
            messages.insert(0, {"role": "system", "content": self.custom_system_prompt})
        return messages

    def _get_clean_question(self, ad: AgentData) -> str:
        for m in ad.messages:
            if m.get("role") == "user":
                return m.get("content", "").strip()
        return ""

    _QUESTION_MARKERS = re.compile(
        r"(?:considering|based\s+on|according\s+to|which\s+of|what\s+(?:is|are|would|should))",
        re.IGNORECASE,
    )

    def _extract_case_narrative(self, ad: AgentData) -> str:
        text = self._get_clean_question(ad)
        if not text:
            return ""
        search_text = text[:800]
        m = self._QUESTION_MARKERS.search(search_text)
        if m and m.start() > 50:
            return text[:m.start()].strip()
        return ""

    _REGION_KEYWORDS = {
        "US": ["us", "u.s.", "united states", "fda", "medwatch"],
        "EU": ["eu", "european", "ema", "gvp", "eudravigilance"],
    }

    def _infer_region(self, ad: AgentData) -> str:
        q = self._get_clean_question(ad).lower()
        for region, keywords in self._REGION_KEYWORDS.items():
            if any(k in q for k in keywords):
                return region
        return "GLOBAL"

    # An explicit field wins over anything parsed out of the case text.
    _CASE_DATE_FIELDS = ("case_date", "received_date", "receipt_date", "as_of_date")
    _CASE_DATE_LINE = re.compile(
        r"(?:case|report|receipt|received|reported)\s*(?:date)?\s*[:\-]\s*"
        r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{8})", re.IGNORECASE)

    def _infer_case_date(self, ad: AgentData) -> str:
        """The date of the case, which bounds every query of this episode.

        Read from the task record first. Falling back to the case text is a
        convenience for records that carry the date only in prose; when neither
        gives a date the episode runs ungated, which the loop logs once so that
        a silently ungated run is visible rather than assumed.
        """
        extra_info = ad.extra_fields.get("_extra_info") or {}
        if isinstance(extra_info, dict):
            for key in self._CASE_DATE_FIELDS:
                value = extra_info.get(key)
                if value:
                    return str(value)
        m = self._CASE_DATE_LINE.search(self._get_clean_question(ad) or "")
        if m:
            return m.group(1)
        if not getattr(self, "_warned_no_case_date", False):
            self._warned_no_case_date = True
            logger.warning("[DATE] no case date on this task; queries run ungated")
        return ""

    def _get_data_source(self, ad: AgentData) -> str:
        extra_info = ad.extra_fields.get("_extra_info") or {}
        if isinstance(extra_info, dict):
            for key in ("task_id", "ability", "task", "data_source"):
                value = extra_info.get(key)
                if isinstance(value, str) and value:
                    return value
        gt = ad.ground_truth if isinstance(ad.ground_truth, dict) else {}
        for key in ("task_id", "ability", "task", "data_source"):
            value = gt.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    def _retrieved_tool_prefixes(self, ad: AgentData) -> set[str]:
        prefixes = set()
        for item in ad.retrieved_evidence:
            if not isinstance(item, dict):
                continue
            structured_items = item.get("items") or []
            found_structured_prefix = False
            for evidence in structured_items:
                if not isinstance(evidence, dict):
                    continue
                ref_id = str(evidence.get("ref_id") or "").strip().upper()
                match = re.match(r"^\[?([LKGFM])(?:\d|_|-|\])", ref_id)
                if match:
                    prefixes.add(match.group(1))
                    found_structured_prefix = True
                    continue
                source = str(evidence.get("source") or "").strip().lower()
                for source_name, source_prefix in (
                    ("label", "L"), ("guideline", "G"), ("faers", "F"),
                    ("meddra", "M"), ("knowledge_graph", "K"), ("kg", "K"),
                ):
                    if source_name in source:
                        prefixes.add(source_prefix)
                        found_structured_prefix = True
                        break

            # Legacy/cached traces may not carry structured provenance. Keep a
            # conservative tool-name fallback for those only; never override
            # real returned ref_ids with a tool's nominal capability.
            if not structured_items or not found_structured_prefix:
                prefix = TOOL_NAME_TO_PREFIX.get(item.get("tool", ""))
                if prefix:
                    prefixes.add(prefix)
        return prefixes

    def _retrieved_tool_capabilities(self, ad: AgentData) -> set[str]:
        return {
            TOOL_NAME_TO_CAPABILITY[item.get("tool", "")]
            for item in ad.retrieved_evidence if isinstance(item, dict)
            and item.get("tool", "") in TOOL_NAME_TO_CAPABILITY
        }

    def _build_next_step_instruction(self, ad: AgentData) -> str:
        required = _required_tools_for_data_source(self._get_data_source(ad))
        retrieved = self._retrieved_tool_prefixes(ad)
        capabilities = self._retrieved_tool_capabilities(ad)
        missing_required = sorted(required - retrieved)

        if ad.search_count == 0:
            return (
                "Continue. You must call a tool before providing <answer>. "
                f"Use <{_THINK_TAG}> to plan the next retrieval."
            )

        if missing_required:
            missing_names = ", ".join(TOOL_PREFIX_NAMES[p] for p in missing_required)
            return (
                "Do NOT provide <answer> yet. First write <reasoning> and <evidence> for the current pack, "
                f"then retrieve the missing canonical source(s): {missing_names}."
            )

        narrow_lookup = self._get_data_source(ad).strip().lower().removeprefix("pv_") == "meddra_coding"
        capability_target = 1 if narrow_lookup else 2
        if len(capabilities) < capability_target:
            return (
                "Do NOT provide <answer> yet. First write <reasoning> and <evidence> for the current pack, "
                "then call a different, case-relevant tool capability for an unresolved factor. "
                "Repeating another variant of the same capability does not add diversity."
            )

        return (
            "Write <reasoning> about this evidence, then <evidence> with ref_ids. "
            "If a key gap remains, call another tool; otherwise provide <answer>."
        )

    # ------------------------------------------------------------------
    # Static builders (for offline / evaluation use)
    # ------------------------------------------------------------------

    @staticmethod
    def build_prompt(question_text: str, system_prompt: str = None):
        p = system_prompt or DEFAULT_SYSTEM_PROMPT
        return [
            {"role": "system", "content": p},
            {"role": "user", "content": question_text},
        ]
