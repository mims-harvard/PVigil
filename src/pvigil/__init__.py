"""PVigil — an evidence-grounded agent for pharmacovigilance assessment.

The package is deliberately thin. Each piece is usable on its own:

    pvigil.agent      the multi-turn rollout loop (a verl AgentLoop) + the
                      single source of truth for the system prompt
    pvigil.reward     the RL reward of the environment, as published
    pvigil.tools      the nine retrieval actions, exposed as verl tools
    pvigil.atlas      a thin HTTP client for the PVAtlas evidence service
    pvigil.data       SFT and RL dataset construction
    pvigil.inference  the same loop outside training, and PVigil, the class
                      you call

Training is driven by configuration, not by this package: see configs/ and
scripts/. Nothing here reads a hard-coded filesystem path; everything that
points outside the repository is an environment variable documented in
guide/configuration.md.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
