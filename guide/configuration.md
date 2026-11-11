# Configuration

Everything that points outside the repository is an environment variable. There
are no machine-specific defaults: a wrong path gives an error, not a silently
different run. `make check` enforces this.

Copy `.env.template` to `.env` (gitignored) and fill it in; `scripts/_common.sh`
sources it and refuses to start when a required variable is missing.

## Required

| Variable | Used by | Meaning |
|---|---|---|
| `PVIGIL_DATA_DIR` | SFT, RL | where generated parquet lives; never committed |
| `PVIGIL_BASE_MODEL` | SFT | HF id or local path for the SFT init |
| `PVIGIL_SFT_CKPT` | RL | merged SFT checkpoint the RL run starts from |
| `PVIGIL_CKPT_DIR` | SFT, RL | where checkpoints are written |
| `PVATLAS_BASE_URL` | RL, eval | the PVAtlas service |

## The two that change results quietly

**`PVIGIL_EVIDENCE_ITEM_CHARS`** (default 2000). Each evidence item is truncated
to this many characters before the model sees it. A low cap cuts drug-label
tables mid-row and clips guideline sections mid-sentence, so lowering it changes
what the model can read, not just a buffer size. Set it explicitly to whatever a
run used when reproducing that run's numbers.

**`PVIGIL_AGENT_REWARD_MODULE`** (default `pvigil.reward.reward`). The reward is
computed in the Ray rollout worker, *not* through verl's
`custom_reward_function`, because it depends on the rollout trace and the driver
never sees the trace. A config that names a reward module therefore does nothing
on its own. The loop logs the active module once per run:

```
[PV_AGENT_REWARD] active reward module = pvigil.reward.reward
```

Grep for that line before believing a reward change took effect. See
`src/pvigil/reward/verl_hook.py`.

## Optional

| Variable | Default | Effect when unset |
|---|---|---|
| `PVIGIL_JUDGE_ENABLE` | `0` | the reward's LLM judge is off; its multiplier fails open, so runs stay reproducible with no API access |
| `NLI_SERVER_URL` | — | the entailment-based support term is skipped |
| `PVATLAS_INDEX_DIR` | — | entity resolution uses the server alone, with no local fallback index |
| `PVIGIL_EXT_DIR` | — | `Tool_RAG` and `resolve_drug_name` return an explicit error; the built-in task table is used. Point it at the PVAtlas repository's `tools/` directory to enable them |
| `PVIGIL_DRIVER_REWARD` | `0` | `1` moves scoring to the driver, where a whole group of rollouts is visible at once |

Credentials are read from a file, never from the repository:
`PVIGIL_JUDGE_CREDS_FILE` (default `.azure_judge_creds.json`, gitignored, `chmod 600`).
