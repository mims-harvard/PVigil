#!/usr/bin/env python3
"""Turn a file of assessment tasks into the parquet pair that verl trains on.

Input is one JSON object per line. Only these fields are read:

    question      str                 the task stem shown to the model
    options       list[str] | dict    answer options; a list is lettered A, B, C...
    correct_answer str                the option letter
    task_id       str   (optional)    activity identifier, used for balancing
    task_name     str   (optional)    human-readable activity name
    task_uid      str   (optional)    stable id; defaults to the line number
    pass_count    int   (optional)    how many of k reference episodes were correct

Output is two parquet files in the verl RL schema:

    prompt        [{"role": "user", "content": <stem + options>}]
    data_source   the split name
    ability       task_id, so that verl can report metrics per activity
    reward_model  {"style": "custom", "ground_truth": {"correct_answer": ...}}
    extra_info    ids, the activity, the sampling weight and the stem

The system prompt is NOT stored in the parquet. The agent loop adds it at
runtime from pvigil.agent.prompts, which is md5-guarded, so a row built today
cannot drift away from the prompt the policy was trained on.

Task selection follows the paper. GRPO learns from differences in reward inside
a group, so a task that the initial policy always solves and a task it never
solves both give an advantage of zero and spend rollout compute for nothing.
Pass `--pass-at-k` with the number of reference episodes to keep the band in
between, and `--balance` to sample the activities evenly.

    python -m pvigil.data.build_rl_dataset \
        --tasks tasks.jsonl --out-dir "$PVIGIL_DATA_DIR" \
        --pass-at-k 4 --keep-band 1 3 --balance --val-size 200
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def build_prompt(task: dict[str, Any]) -> str:
    """Render one task as the user turn.

    The agent loop and the reward both read the answer back out of this text,
    so the layout here is part of the interface and not a presentation choice.
    """
    stem = task.get("question") or task.get("question_stem") or ""
    opts = task.get("options")
    if isinstance(opts, dict):
        lines = [f"{k}. {v}" for k, v in sorted(opts.items())]
    elif isinstance(opts, list):
        lines = [f"{chr(65 + i)}. {o}" for i, o in enumerate(opts)]
    else:
        lines = []
    if not lines:
        return stem
    return stem + "\n\nOptions:\n" + "\n".join(lines)


def make_row(task: dict[str, Any], split: str, weight: float = 1.0) -> dict[str, Any] | None:
    prompt = build_prompt(task)
    answer = str(task.get("correct_answer") or "").strip().upper()
    if not prompt or not answer:
        return None
    return {
        "prompt": [{"role": "user", "content": prompt}],
        "data_source": split,
        "ability": task.get("task_id") or "pv_assessment",
        "reward_model": {"style": "custom",
                         "ground_truth": {"correct_answer": answer}},
        "extra_info": {
            "task_uid": str(task.get("task_uid", "")),
            "task_id": task.get("task_id", ""),
            "task_name": task.get("task_name", ""),
            "weight": weight,
            "pass_count": task.get("pass_count"),
            # The reward reads the stem back from here to check which records a
            # step could have been grounded in.
            "question": prompt,
        },
    }


def read_tasks(path: Path, select: set[str] | None) -> list[dict[str, Any]]:
    """Stream the task file. Question text is copied, never printed."""
    out = []
    with path.open() as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                task = json.loads(line)
            except json.JSONDecodeError:
                continue
            task.setdefault("task_uid", str(i))
            if select is not None and str(task["task_uid"]) not in select:
                continue
            out.append(task)
    return out


def keep_difficulty_band(tasks: list[dict[str, Any]], k: int,
                         lo: int, hi: int) -> list[dict[str, Any]]:
    """Drop the tasks that give GRPO no gradient.

    `pass_count` is how many of k reference episodes reached the correct answer.
    A task is kept when lo <= pass_count <= hi. Tasks without a pass_count are
    kept, so that an unscored file still builds.
    """
    kept, dropped = [], Counter()
    for t in tasks:
        pc = t.get("pass_count")
        if pc is None:
            kept.append(t)
            continue
        pc = int(pc)
        if pc < 0 or pc > k:
            dropped["out of range"] += 1
        elif pc < lo:
            dropped[f"never solved (pass@{k} <= {lo - 1})"] += 1
        elif pc > hi:
            dropped[f"always solved (pass@{k} >= {hi + 1})"] += 1
        else:
            kept.append(t)
    for reason, n in dropped.most_common():
        print(f"  dropped {n:6,}  {reason}")
    return kept


def balance_activities(tasks: list[dict[str, Any]], rng: random.Random,
                       power: float = 0.5) -> list[dict[str, Any]]:
    """Weight the tasks so that no activity dominates the batches.

    The weight of an activity is n**-power, normalised to a mean of one. At
    power 0 nothing changes; at power 1 every activity contributes equally
    regardless of how many tasks it has. The default is the square root in
    between, which lifts the small activities without starving the large ones.
    """
    by_act = defaultdict(list)
    for t in tasks:
        by_act[t.get("task_id") or "unknown"].append(t)
    raw = {a: len(v) ** -power for a, v in by_act.items()}
    mean = sum(raw[a] * len(by_act[a]) for a in by_act) / max(1, len(tasks))
    for act, group in sorted(by_act.items(), key=lambda kv: -len(kv[1])):
        w = raw[act] / mean if mean else 1.0
        for t in group:
            t["_weight"] = w
        print(f"  {act:<34} n={len(group):6,}  weight={w:.3f}")
    return tasks


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, type=Path,
                    help="JSONL of assessment tasks")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--train-name", default="rl_train.parquet")
    ap.add_argument("--val-name", default="rl_val.parquet")
    ap.add_argument("--select", type=Path,
                    help="file of task_uids, one per line; keep only these")
    ap.add_argument("--pass-at-k", type=int, default=0,
                    help="number of reference episodes behind pass_count; "
                         "0 disables the difficulty band")
    ap.add_argument("--keep-band", type=int, nargs=2, metavar=("LO", "HI"),
                    help="keep LO <= pass_count <= HI (default: 1 .. k-1)")
    ap.add_argument("--balance", action="store_true",
                    help="weight activities by n**-power")
    ap.add_argument("--balance-power", type=float, default=0.5)
    ap.add_argument("--val-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    select = None
    if args.select:
        select = {ln.strip() for ln in args.select.open() if ln.strip()}
        print(f"selection list: {len(select)} task_uids")

    tasks = read_tasks(args.tasks, select)
    print(f"read {len(tasks):,} tasks")
    if not tasks:
        raise SystemExit("ERROR: no tasks read; check --tasks and --select")

    if args.pass_at_k:
        lo, hi = args.keep_band or (1, args.pass_at_k - 1)
        print(f"difficulty band: keep {lo} <= pass_count <= {hi} of k={args.pass_at_k}")
        tasks = keep_difficulty_band(tasks, args.pass_at_k, lo, hi)
        print(f"  kept {len(tasks):,}")
        if not tasks:
            raise SystemExit("ERROR: the difficulty band kept nothing")

    rng = random.Random(args.seed)
    if args.balance:
        print("activity balance:")
        balance_activities(tasks, rng, args.balance_power)

    rng.shuffle(tasks)
    n_val = min(args.val_size, max(0, len(tasks) - 1))
    val_tasks, train_tasks = tasks[:n_val], tasks[n_val:]

    def rows(group, split):
        out = [make_row(t, split, t.get("_weight", 1.0)) for t in group]
        return [r for r in out if r is not None]

    train, val = rows(train_tasks, "train"), rows(val_tasks, "validation")
    if not train:
        raise SystemExit("ERROR: every task was missing a stem or a correct answer")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / args.train_name
    val_path = args.out_dir / args.val_name
    pd.DataFrame(train).to_parquet(train_path, index=False)
    pd.DataFrame(val).to_parquet(val_path, index=False)

    print(f"\nwrote {train_path}  ({len(train):,} rows)")
    print(f"wrote {val_path}  ({len(val):,} rows)")
    acts = Counter(r["ability"] for r in train)
    print("train activities:")
    for act, n in acts.most_common():
        print(f"  {act:<34} {n:6,}")


if __name__ == "__main__":
    main()
