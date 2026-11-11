"""What an episode returns.

Named result rather than types because a module called types.py sitting next to
code that does `from types import SimpleNamespace` is a trap: the two resolve
differently depending on how the file is run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ReasoningStep:
    """One reasoning step and the records attached to it.

    `records` holds the identifiers the model attached. `supported` is None
    unless the records were checked against what the queries actually returned;
    False means the model attached an identifier no query in this episode
    returned, which is the one failure a reader should always be shown.
    """

    text: str
    records: List[str] = field(default_factory=list)
    supported: Optional[bool] = None


@dataclass
class TurnEvent:
    """Emitted by PVigil.stream() as the episode runs."""

    turn: int
    kind: str                     # "think" | "reasoning" | "query" | "records" | "answer"
    text: str = ""
    action: Optional[str] = None  # the query action, for kind == "query"
    arguments: Dict[str, Any] = field(default_factory=dict)
    records: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class AnswerResult:
    """The outcome of one episode."""

    answer: str
    option: Optional[str] = None          # the chosen letter, when options were given
    steps: List[ReasoningStep] = field(default_factory=list)
    actions: List[Dict[str, Any]] = field(default_factory=list)
    records: List[Dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    finished: bool = True                 # False if the turn limit was reached first
    raw: str = ""

    @property
    def cited(self) -> List[str]:
        """Every record identifier attached to any step, in order, deduplicated."""
        seen, out = set(), []
        for s in self.steps:
            for r in s.records:
                if r not in seen:
                    seen.add(r)
                    out.append(r)
        return out

    def __str__(self) -> str:
        head = self.option or self.answer
        return f"{head}  ({len(self.steps)} steps, {len(self.actions)} queries, {self.turns} turns)"
