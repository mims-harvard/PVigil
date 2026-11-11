"""Inference: run one episode against a served model and a live PVAtlas.

This is the same loop the policy was trained in -- the model writes its blocks,
emits one of the nine query actions, receives the records PVAtlas returns under
the rules of the case, and continues until it answers or runs out of turns.

    from pvigil.inference import PVigil

    agent = PVigil(model="...", vllm_url="http://localhost:30000/v1",
                   atlas_url="http://localhost:8010")
    result = agent.answer("Is this hepatotoxicity expected for amoxicillin-clavulanate?")
    print(result.answer)
    for step in result.steps:
        print(step.text, step.records)
"""

from .agent import PVigil
from .result import AnswerResult, ReasoningStep, TurnEvent

__all__ = ["PVigil", "AnswerResult", "ReasoningStep", "TurnEvent"]
