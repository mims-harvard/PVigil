"""Tool schemas and curation caps shared by the dataset builders.

The schemas are read from the repository's own configs/tools.yaml, so the tools
an SFT episode is built against are exactly the tools the agent is given at
rollout. They used to be read from a separate copy of the tool config, which is
one more place for the two to drift apart.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List


def _default_tool_config() -> Path:
    root = os.environ.get("PVIGIL_ROOT")
    if root:
        return Path(root) / "configs" / "tools.yaml"
    # src/pvigil/data/tool_schemas.py -> repository root
    return Path(__file__).resolve().parents[3] / "configs" / "tools.yaml"


TOOL_CONFIG_YAML = Path(os.environ.get("PVIGIL_TOOL_CONFIG", _default_tool_config()))


def load_tool_schemas(path: Path | str | None = None) -> List[Dict[str, Any]]:
    """Return the OpenAI-style function schemas declared in the tool config."""
    import yaml

    cfg_path = Path(path) if path is not None else TOOL_CONFIG_YAML
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"tool config not found: {cfg_path}. Set PVIGIL_TOOL_CONFIG, or "
            f"PVIGIL_ROOT to the repository root."
        )
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    schemas = [
        entry["tool_schema"]
        for entry in (cfg.get("tools") or [])
        if isinstance(entry.get("tool_schema"), dict)
        and entry["tool_schema"].get("type") == "function"
    ]
    if not schemas:
        raise ValueError(f"no function tool schemas in {cfg_path}")
    return schemas


# Curation caps.
#
# The activities with the highest question counts and the simplest output format
# will dominate a teacher corpus unless they are capped. Capping them keeps the
# student from over-learning lookup patterns at the expense of the reasoning
# activities. An activity with no entry is uncapped.
# Per-activity caps for the optional SFT curation pass. An activity whose
# episodes are cheap to produce will otherwise take over the corpus; an
# activity absent from this dict is left uncapped. Override with --caps_json.
DEFAULT_CAPS: Dict[str, int] = {
    "meddra_coding": 1500,
    "case_validity": 500,
    "expedited_reporting": 400,
    "follow_up": 1500,
    "reporter_quality": 800,
}
