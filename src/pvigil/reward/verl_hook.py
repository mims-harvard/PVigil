"""Placeholder that satisfies verl's `custom_reward_function.path`.

READ THIS BEFORE TRYING TO CHANGE THE REWARD.

verl requires `custom_reward_function.path` to point at an importable file, but
in this project the reward is NOT computed through that hook. It is computed
inside the agent loop, in the Ray rollout worker, and returned through verl's
`reward_score` channel:

    pvigil/agent/loop.py  ->  PVIGIL_AGENT_REWARD_MODULE  ->  pvigil.reward.compute_score

The reason is that the reward depends on the rollout trace (which tools were
called, which evidence ids were cited, whether each claim was supported). The
driver never sees the trace; only the worker that produced it does.

In the original research tree the file this replaces was zero bytes, which made
the config look as though a custom reward function were active when none was.
That ambiguity cost real debugging time: a config pointing at a reward module
had no effect while the loop silently used a different module. The loop now logs
the active reward module once per run, as `[PV_AGENT_REWARD] active reward
module = ...` on stderr. Check that line before trusting any reward change.

To change the reward, set PVIGIL_AGENT_REWARD_MODULE, or edit
pvigil/reward/reward.py. Editing this file does nothing.

One exception: PVIGIL_DRIVER_REWARD=1 moves scoring to the driver so that a
scores of a group can be compared before they are used, which needs all
rollouts of a question at once. That path also does not come through here.
"""

from typing import Any


def compute_score(*args: Any, **kwargs: Any):
    """Never called. See the module docstring."""
    raise RuntimeError(
        "pvigil.reward.verl_hook.compute_score was called. It should not be: "
        "the reward is computed in the agent loop and returned via reward_score. "
        "If you are seeing this, verl's reward path changed — check "
        "reward_model.reward_manager and actor_rollout_ref.rollout.agent in your "
        "RL config against configs/rl/grpo.yaml."
    )
