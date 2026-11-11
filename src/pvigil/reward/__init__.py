"""The RL reward of the environment, as published.

`compute_score` is the entry point verl calls. It is re-exported here so that
PVIGIL_AGENT_REWARD_MODULE=pvigil.reward works as well as the default
pvigil.reward.reward.
"""

from .reward import compute_score

__all__ = ["compute_score"]
