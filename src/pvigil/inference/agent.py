"""The PVigil agent, as a library.

One class, one call. Everything that makes the answer checkable -- the reasoning
steps, the records attached to each, the queries the model chose -- comes back on
the result rather than being printed.

    from pvigil.inference import PVigil

    agent = PVigil(model="mims-harvard/PVigil", atlas_url="http://localhost:8010")
    r = agent.answer("Is cholestatic hepatitis expected for amoxicillin-clavulanate?")
    print(r.answer)
    for s in r.steps:
        print(" -", s.text, s.records)

The episode runs the same loop as training: the model writes its blocks, emits
one of the nine query actions, receives what PVAtlas returns under the rules of
the case, and continues until it answers or reaches the turn limit.
"""

from __future__ import annotations

import asyncio
import os
import re
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence

from .result import AnswerResult, ReasoningStep, TurnEvent

_REASONING = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_EVIDENCE = re.compile(r"<evidence>(.*?)</evidence>", re.DOTALL | re.IGNORECASE)
_ITEM_ID = re.compile(r'(?:ref_id|id)\s*=\s*"([^"]+)"', re.IGNORECASE)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_OPTION = re.compile(r"\b([A-E])\b")


def parse_trace(trace: str, returned_ids: Optional[Sequence[str]] = None) -> List[ReasoningStep]:
    """Pair each <reasoning> block with the <evidence> block that follows it.

    The paper's reasoning trace is a sequence of (step, attached records). The
    model may write several steps in one turn, or several turns between two
    steps, so the pairing is positional over the whole episode rather than
    per-turn.

    When `returned_ids` is given, each step is marked supported or not by whether
    every identifier it attached was actually returned by a query in this
    episode. That is the validity check the reward applies, and it is the first
    thing a reader should be able to see.
    """
    known = set(returned_ids or ())
    steps: List[ReasoningStep] = []
    for m in _REASONING.finditer(trace):
        text = m.group(1).strip()
        tail = trace[m.end():]
        ev = _EVIDENCE.search(tail)
        records: List[str] = []
        # Only take an evidence block that belongs to this step: one that is not
        # separated from it by the next reasoning block.
        if ev:
            nxt = _REASONING.search(tail)
            if nxt is None or ev.start() < nxt.start():
                records = _ITEM_ID.findall(ev.group(1))
        supported = None
        if known and records:
            supported = all(r in known for r in records)
        steps.append(ReasoningStep(text=text, records=records, supported=supported))
    return steps


class PVigil:
    """An evidence-grounded agent for pharmacovigilance assessment.

    Parameters
    ----------
    model:
        The model name as the serving endpoint knows it.
    base_url:
        An OpenAI-compatible endpoint serving that model. Defaults to
        PVIGIL_API_BASE, else http://localhost:30000/v1.
    atlas_url:
        A running PVAtlas. Defaults to PVATLAS_BASE_URL. **Required**: without it
        the agent has nothing to query, and it will answer from parametric
        memory instead of from records, which is the failure this whole system
        exists to avoid. The constructor refuses rather than letting that happen
        quietly.
    max_turns, temperature, top_p, max_new_tokens:
        Decoding and episode limits. The defaults match training.
    """

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        atlas_url: Optional[str] = None,
        *,
        max_turns: Optional[int] = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_new_tokens: int = 2048,
        concurrency: int = 8,
        timeout: float = 300.0,
    ) -> None:
        self.model = model
        self.base_url = base_url or os.getenv("PVIGIL_API_BASE", "http://localhost:30000/v1")
        self.atlas_url = atlas_url or os.getenv("PVATLAS_BASE_URL", "")
        if not self.atlas_url:
            raise ValueError(
                "PVigil needs a running PVAtlas. Pass atlas_url=... or set "
                "PVATLAS_BASE_URL. Without it the agent cannot retrieve anything "
                "and will answer from memory rather than from records."
            )
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.concurrency = concurrency
        self.timeout = timeout
        if max_turns is not None:
            os.environ["PVIGIL_MAX_TURNS"] = str(max_turns)
        self.max_turns = max_turns

    # -- public API ----------------------------------------------------------

    def answer(
        self,
        question: str,
        *,
        case: str = "",
        case_date: str = "",
        options: Optional[Sequence[str]] = None,
        task_name: str = "",
    ) -> AnswerResult:
        """Run one episode and return its outcome.

        `case` is the report narrative, if there is one. `options` turns the task
        into a multiple-choice assessment and makes `result.option` the chosen
        letter; without options the model answers in prose.

        `task_name` is recorded on the result so you can group your own runs by
        activity. It is never shown to the model and never reaches a query: the
        agent must work out what kind of assessment this is from the case and the
        question, as it would from a report arriving with no label on it.

        `case_date` is the date the report was received, as "YYYY-MM-DD". Every
        query of the episode then returns only records dated before it, which
        is how the agent was trained and the only setting in which a result is
        comparable with one from the paper. Left empty, the date is read from
        the case text if it states one, and otherwise the episode runs without
        the rule and the agent may cite a record that postdates the case.
        """
        return asyncio.run(self.aanswer(question, case=case, case_date=case_date,
                                        options=options, task_name=task_name))

    async def aanswer(
        self,
        question: str,
        *,
        case: str = "",
        case_date: str = "",
        options: Optional[Sequence[str]] = None,
        task_name: str = "",
    ) -> AnswerResult:
        """Async form of :meth:`answer`."""
        import httpx
        import openai

        from . import loop as _loop

        q: Dict[str, Any] = {
            "pair_id": "query",
            "question_stem": f"{case}\n\n{question}".strip() if case else question,
            "options": list(options or []),
            "task_name": task_name,
            "case_date": case_date,
        }
        args = SimpleNamespace(
            model_key=self.model,
            hf_id=self.model,
            api_base=self.base_url,
            retriever_url=self.atlas_url,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            concurrency=self.concurrency,
        )
        client = openai.AsyncOpenAI(base_url=self.base_url, api_key="EMPTY",
                                    timeout=self.timeout)
        sem = asyncio.Semaphore(self.concurrency)
        async with httpx.AsyncClient(timeout=self.timeout) as http_client:
            raw = await _loop.run_episode(client, self.model, http_client,
                                          self.atlas_url, q, 0, sem, args)
        return self._to_result(raw, options)

    def stream(
        self,
        question: str,
        *,
        case: str = "",
        case_date: str = "",
        options: Optional[Sequence[str]] = None,
        task_name: str = "",
    ) -> Iterator[TurnEvent]:
        """Run an episode and yield what happened, in order.

        The episode is run to completion first and then replayed, because the
        loop reports per-turn rather than per-token. Events are
        reasoning / query / records / answer, which is the granularity worth
        watching: what the model concluded, and what it asked for next.
        """
        result = self.answer(question, case=case, case_date=case_date,
                             options=options, task_name=task_name)
        turn = 0
        for step in result.steps:
            turn += 1
            yield TurnEvent(turn=turn, kind="reasoning", text=step.text,
                            records=[{"ref_id": r} for r in step.records])
        for call in result.actions:
            turn += 1
            yield TurnEvent(turn=turn, kind="query", action=call.get("tool", ""),
                            arguments=call.get("args", {}) or {})
        yield TurnEvent(turn=turn + 1, kind="answer", text=result.answer)

    @staticmethod
    def map_to_option(result: AnswerResult, options: Sequence[str]) -> Optional[str]:
        """The option letter the answer corresponds to, or None.

        Prefers a letter the model stated. Falls back to the option whose text
        appears in the answer, and returns None when nothing matches, rather
        than guessing -- a guessed option is indistinguishable from a real one
        in an accuracy number.
        """
        if result.option:
            return result.option
        low = result.answer.lower()
        hits = [chr(ord("A") + i) for i, opt in enumerate(options)
                if str(opt).strip() and str(opt).strip().lower() in low]
        return hits[0] if len(hits) == 1 else None

    # -- internals -----------------------------------------------------------

    def _to_result(self, raw: Dict[str, Any], options: Optional[Sequence[str]]) -> AnswerResult:
        trace = raw.get("full_trace", "") or ""
        calls = raw.get("tool_calls", []) or []

        records: List[Dict[str, Any]] = []
        returned_ids: List[str] = []
        for call in calls:
            for m in re.finditer(r"\[([^\]]+)\]\s*\(([^)]+)\)", call.get("evidence_text", "") or ""):
                rid = m.group(1).strip()
                returned_ids.append(rid)
                records.append({"ref_id": rid, "source": m.group(2).strip(),
                                "action": call.get("tool", "")})

        steps = parse_trace(trace, returned_ids)

        answer_match = _ANSWER.search(trace)
        answer_text = answer_match.group(1).strip() if answer_match else ""
        option = (raw.get("predicted") or "").strip().upper() or None
        if option and not _OPTION.fullmatch(option):
            option = None
        if not answer_text and option:
            answer_text = option

        return AnswerResult(
            answer=answer_text,
            option=option,
            steps=steps,
            actions=[{"tool": c.get("tool"), "args": c.get("args")} for c in calls],
            records=records,
            turns=int(raw.get("num_turns", 0) or 0),
            finished=bool(answer_text or option),
            raw=trace,
        )
