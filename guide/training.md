# Training

Three stages. Each is one script, and each refuses to start rather than run in a
degraded mode.

```
teacher trajectories ──▶ SFT ──▶ RL (GRPO over the agent loop) ──▶ eval
                                   ▲
                                   └── PVAtlas, live, over HTTP
```

## 0. Install

```bash
pip install -e ".[train,eval]"
cp .env.template .env      # then fill it in
```

verl, torch and ray are an extra (`[train]`) so that inference-only users are not
forced to install the training stack.

## 1. SFT

```bash
scripts/prepare_data.sh sft
scripts/train_sft.sh
```

Full fine-tune, multi-turn, `<think>` preserved, `max_length` 16384. The long
context is not optional: a step's reasoning plus its evidence pack does not fit
in 8k, and truncation silently removes the evidence the next turn cites.

Config: `configs/sft/qwen3_8b.yaml`. Override anything from the command line —
the arguments are passed straight through to hydra:

```bash
scripts/train_sft.sh optim.lr=1e-5 trainer.total_epochs=2
```

## 2. RL

```bash
scripts/prepare_data.sh rl
scripts/train_rl.sh
```

GRPO, `n=8` rollouts per prompt, group-centred advantage. Every rollout is a real
multi-turn episode against a live PVAtlas, so `train_rl.sh` checks `/health`
first and exits if the service is down. **This check is the point.** A retrieval
outage does not crash training — the agent receives empty tool results and learns
to answer from parametric memory, which produces a run that looks mediocre rather
than broken.

Two things worth knowing before you tune it:

- **The reward is not where the config says it is.** It runs in the rollout
  worker. `configs/rl/grpo.yaml` points `custom_reward_function` at
  `verl_hook.py`, which raises if it is ever called. Read that file.
- **Group-centring cancels constants.** A reward term that scores the same
  across a question's rollouts contributes nothing to the advantage. A term
  must *vary within a group* to do any work, which is a stronger requirement
  than "correlates with quality".

## 3. Evaluation

```bash
scripts/run_eval.sh --hf_id <ckpt> --model_key pvigil --questions bench.jsonl
```

Serve the checkpoint with vLLM on `PVIGIL_API_BASE` first. One response per
task, at temperature 0.6 and top-p 0.95 when the model queries, and greedily
when it does not. pass@k is used only to score the difficulty of training
tasks, not to report accuracy.

One caution on reading results. Two runs of the same checkpoint on the same
data do not agree item for item, and the difference between two accuracy
numbers is easily smaller than that noise. Judge a change with a paired test
(McNemar on the same items), never by differencing two accuracy numbers.
