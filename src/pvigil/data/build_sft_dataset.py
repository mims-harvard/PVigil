#!/usr/bin/env python3
"""Turn teacher episodes into the parquet pair that the SFT trainer reads.

Input is one JSON object per line, one line per episode. The episode carries
the full message list, the activity, a stable id and the coarse flags written
when it was generated. Two passes over the file, so that peak memory is one
batch and not the whole corpus:

  pass 1  read the light fields only, apply the acceptance rules and work out
          the train/validation split
  pass 2  re-stream and write the accepted episodes to parquet

An episode is accepted only when it reached the correct answer, issued at
least one query, has at least one reasoning step whose attached record
supports it, and carries no identifier that the queries of that episode did
not return. These are the rules of the reward, so that nothing enters SFT
that the reward would have scored at zero.

The split is by task, never by episode, so that two episodes of the same task
cannot land on both sides of it.

    python -m pvigil.data.build_sft_dataset \
        --input episodes.jsonl --out-dir "$PVIGIL_DATA_DIR" --apply_curation
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .tool_schemas import DEFAULT_CAPS, load_tool_schemas
from .filter_episodes import (  # noqa: E402
    load_tool_spec, normalize_record, passes_design_filter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", dest="out_dir", default="data")
    ap.add_argument("--output_train", default="")
    ap.add_argument("--output_val", default="")
    ap.add_argument("--val_ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--apply_curation", action="store_true")
    ap.add_argument("--enable_thinking", action="store_true", default=True)
    ap.add_argument("--batch_size", type=int, default=2000)
    ap.add_argument("--no_design_filter", action="store_true",
                    help="disable design-aligned filter+normalize (coarse only)")
    ap.add_argument("--allow_incorrect", action="store_true",
                    help="keep design-valid traces even when the teacher's final "
                         "answer is wrong (default: require is_correct, DR-Tulu style "
                         "— only correct trajectories enter SFT)")
    ap.add_argument("--caps_json", default="",
                    help="JSON dict of per-task caps overriding DEFAULT_CAPS, e.g. "
                         '\'{"meddra_coding": 4000}\'. Tasks absent from the dict are '
                         "UNCAPPED. Empty -> use DEFAULT_CAPS.")
    args = ap.parse_args()
    _out = Path(args.out_dir)
    args.output_train = args.output_train or str(_out / "sft_train.parquet")
    args.output_val = args.output_val or str(_out / "sft_val.parquet")
    require_correct = not args.allow_incorrect
    caps = json.loads(args.caps_json) if args.caps_json else DEFAULT_CAPS

    tools = load_tool_schemas()
    print(f"Loaded {len(tools)} tool schemas: "
          f"{[t['function']['name'] for t in tools]}")
    use_design = not args.no_design_filter
    spec = load_tool_spec() if use_design else None
    print(f"Design filter: {'ON (normalize + action/format/grounding checks)' if use_design else 'OFF'}")
    print(f"Correctness filter (is_correct): {'ON (keep only teacher-correct traces)' if require_correct else 'OFF'}")

    # ── Pass 1: lightweight metadata only ──────────────────────────────────
    # A trace is QUALIFIED iff coarse passes_quality_filter AND (if enabled) the
    # design filter passes after normalization. Normalization is deterministic,
    # so pass 2 reproduces the same keep-set + the same rewritten messages.
    print(f"\n[pass1] scanning metadata from {args.input} ...")
    qualified = {}            # key -> task_id
    pq_pass_per_pair = defaultdict(int)   # pair_id -> # qualified traces (difficulty)
    n_total = coarse_only = incorrect_reject = design_reject = 0
    design_reasons = Counter()
    with open(args.input) as f:
        for line in f:
            if not line.strip():
                continue
            n_total += 1
            r = json.loads(line)
            if not r.get("passes_quality_filter"):
                continue
            coarse_only += 1
            # DR-Tulu style: only distill trajectories where the teacher's final
            # answer is correct (drop wrong-answer traces so the student isn't
            # trained on confidently-wrong reasoning).
            if require_correct and not r.get("is_correct"):
                incorrect_reject += 1
                continue
            if use_design:
                normalize_record(r)
                ok, dr = passes_design_filter(r, spec)
                if not ok:
                    design_reject += 1
                    for x in dr:
                        design_reasons[x] += 1
                    continue
            pid = r.get("pair_id", "")
            key = (pid, r.get("sample_idx", 0))
            qualified[key] = r.get("task_id", "?")
            pq_pass_per_pair[pid] += 1
    print(f"[pass1] total={n_total:,}  coarse_pass={coarse_only:,}  "
          f"incorrect_reject={incorrect_reject:,}  design_reject={design_reject:,}  "
          f"qualified={len(qualified):,}")
    if use_design and design_reasons:
        print("[pass1] design reject reasons (among coarse-passing traces):")
        for reason, c in design_reasons.most_common():
            print(f"    {reason:<28} {c:6,}")

    # ── Curation: per-task cap, prefer harder questions (fewer passes) ──────
    if args.apply_curation:
        by_task = defaultdict(list)
        for key, task in qualified.items():
            by_task[task].append(key)
        keep = set()
        print(f"\n[curate] per-task caps (source: {'--caps_json' if args.caps_json else 'DEFAULT_CAPS'}): {caps}")
        for task, keys in sorted(by_task.items(), key=lambda kv: -len(kv[1])):
            cap = caps.get(task)
            keys_sorted = sorted(
                keys,
                key=lambda k: (pq_pass_per_pair.get(k[0], 4), k[0], k[1]),
            )
            kept = keys_sorted[:cap] if cap is not None and len(keys_sorted) > cap else keys_sorted
            keep.update(kept)
            print(f"  {task:<32} qualified={len(keys):6,}  "
                  f"cap={cap if cap is not None else 'uncapped'!s:>8}  kept={len(kept):6,}")
        print(f"[curate] {len(qualified):,} -> {len(keep):,}")
    else:
        keep = set(qualified.keys())
        print(f"\n[no-curation] keep all qualified: {len(keep):,}")

    if not keep:
        sys.exit("ERROR: 0 traces remain after filtering — nothing to train")

    # ── Split by pair_id (no question leaks across train/val) ──────────────
    pair_ids = sorted({k[0] for k in keep})
    rng = random.Random(args.seed)
    rng.shuffle(pair_ids)
    n_val = max(1, int(len(pair_ids) * args.val_ratio))
    val_ids = set(pair_ids[:n_val])
    train_keys = {k for k in keep if k[0] not in val_ids}
    val_keys = {k for k in keep if k[0] in val_ids}
    print(f"\n[split] by pair_id (val_ratio={args.val_ratio}):")
    print(f"  train: {len(train_keys):,} traces / {len(pair_ids)-len(val_ids):,} questions")
    print(f"  val  : {len(val_keys):,} traces / {len(val_ids):,} questions")

    # ── Pass 2: stream, build rows, batched parquet write ──────────────────
    Path(args.output_train).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_val).parent.mkdir(parents=True, exist_ok=True)

    writers = {"train": None, "val": None}
    schema = {"train": None, "val": None}
    batches = {"train": [], "val": []}
    counts = {"train": 0, "val": 0}
    task_dist = Counter()

    def flush(split):
        if not batches[split]:
            return
        df = pd.DataFrame(batches[split])
        if schema[split] is None:
            tbl = pa.Table.from_pandas(df, preserve_index=False)
            schema[split] = tbl.schema
            writers[split] = pq.ParquetWriter(
                args.output_train if split == "train" else args.output_val,
                schema[split])
        else:
            tbl = pa.Table.from_pandas(df, schema=schema[split], preserve_index=False)
        writers[split].write_table(tbl)
        batches[split].clear()

    print("\n[pass2] writing rows ...")
    with open(args.input) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r.get("pair_id", ""), r.get("sample_idx", 0))
            split = "train" if key in train_keys else ("val" if key in val_keys else None)
            if split is None:
                continue
            if use_design:
                normalize_record(r)   # same deterministic rewrite as pass 1
            row = {
                "messages": r["messages"],
                "tools": tools,
                "enable_thinking": args.enable_thinking,
                "pair_id": r.get("pair_id", ""),
                "task_id": r.get("task_id", ""),
            }
            batches[split].append(row)
            counts[split] += 1
            if split == "train":
                task_dist[r.get("task_id", "?")] += 1
            if len(batches[split]) >= args.batch_size:
                flush(split)
    flush("train")
    flush("val")
    for w in writers.values():
        if w is not None:
            w.close()

    print(f"\nSaved: {args.output_train}  ({counts['train']:,} rows)")
    print(f"Saved: {args.output_val}    ({counts['val']:,} rows)")

    # Sanity check (read back one row group head only)
    head = pq.ParquetFile(args.output_train).read_row_group(0).slice(0, 1).to_pylist()[0]
    print("\nSanity (first train row):")
    print(f"  pair_id        : {head['pair_id']}")
    print(f"  task_id        : {head['task_id']}")
    print(f"  messages count : {len(head['messages'])}")
    print(f"  message roles  : {[m['role'] for m in head['messages']]}")
    print(f"  tools count    : {len(head['tools'])}")
    print(f"  enable_thinking: {head['enable_thinking']}")
    print("\nTrain per-task distribution (top 10):")
    for task, n in task_dist.most_common(10):
        print(f"  {task:<32}  {n:6,}")


if __name__ == "__main__":
    main()
