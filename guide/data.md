# Data

**No data ships with this repository**, by design and in part by licence. This
page says what each step expects so you can supply your own.

## What is not distributable

| | Why |
|---|---|
| The ICSR case corpus | private; not ours to release |
| MedDRA and UMLS vocabularies | licensed; obtain from MSSO / NLM directly |
| Clinical guideline full text (NCCN and others) | copyrighted; not redistributable |
| Model checkpoints | released separately, not through this repository |

The code reaches all of these through PVAtlas over HTTP, so the agent, the
reward and the training loop can be read, modified and tested without any of
them. What you cannot do without them is reproduce the paper's exact numbers.

## The input schemas

Nothing in this repository names a corpus, a pool or a file of ours. Both
builders read a JSONL file that you supply and that you name; what they require
is the fields below.

**Assessment tasks**, for `build_rl_dataset`:

| field | | |
|---|---|---|
| `question` | required | the stem shown to the model |
| `options` | required | a list, lettered A, B, C..., or a dict already keyed by letter |
| `correct_answer` | required | the option letter |
| `task_id` | optional | the activity, used for per-activity metrics and balancing |
| `task_name` | optional | its readable name |
| `task_uid` | optional | a stable id; the line number is used if absent |
| `pass_count` | optional | how many of k reference episodes were correct |
| `case_date` | optional | the date the report was received |

**Teacher episodes**, for `build_sft_dataset`: `messages` (the full turn list),
`task_id`, a stable id, and the flags written when the episode was generated.

## The date of the case

`case_date` is not decoration. Every query of an episode returns only records
dated before it: FAERS reports by receipt date, drug labels by effective date,
and the reports held by the marketing authorization holder by receipt date. A
task without a date runs ungated, and the agent may then cite a record that did
not exist when the case was received — which is exactly the leak the rule is
there to prevent. The loop logs once per run when it finds no date.

One caveat, stated plainly: the rule is implemented in this repository, and it
was **not** in the tool layer that the reported checkpoint was trained and
evaluated against. That layer read a report's receipt date only to compute time
to onset and never used it to bound a query. Runs made with the rule on are
therefore not directly comparable with the numbers in the paper.

## What each step expects

**SFT** — `$PVIGIL_DATA_DIR/sft_{train,val}.parquet`, built by
`scripts/prepare_data.sh sft` from teacher trajectories. Multi-turn schema with
`messages`, `tools`, `enable_thinking`. The `<think>` content must be preserved;
a dataset that strips it trains a different model than the one reported.

**RL** — `$PVIGIL_DATA_DIR/rl_{train,val}.parquet`, built by
`scripts/prepare_data.sh rl`. Columns: `prompt`, `data_source`, `ability`
(= task id), `reward_model.ground_truth`, `extra_info`.

Two things about the RL pool that are easy to get wrong:

- **Difficulty band.** A task the policy already solves every time, and one it
  never solves, both produce a group with no variance and therefore no
  gradient. Selecting for tasks in between matters more than the size of the
  pool. `--pass-at-k` and the band are arguments to the builder.
- **Filter by the *current* policy.** A pool selected against an older
  checkpoint drifts out of band as training moves on.

**Evaluation** — a JSONL benchmark file passed with `--questions`. One record per
task; the runner reads the stem and options and writes predictions next to them.
