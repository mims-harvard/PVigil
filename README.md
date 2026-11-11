# PVigil

**An AI agent for assessing case safety reports worldwide.**

[![Website](https://img.shields.io/badge/website-PVigil-1F4E6E)](https://mims-harvard.github.io/PVigil/)
[![Environment](https://img.shields.io/badge/environment-PVAtlas-2E5E7E)](https://github.com/mims-harvard/PVAtlas)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-6B8E2A)](LICENSE)

A case safety report is filed somewhere in the world and arrives carrying one
assessment task, drawn from 21 activities across the pharmacovigilance
workflow. PVigil queries [PVAtlas](https://github.com/mims-harvard/PVAtlas) —
case safety reports, guidelines, drug labels, drug safety associations, MedDRA
terms and drug pharmacology — under the two rules of that episode, the region
of the case and its date. It writes each reasoning step with the record that
supports it, so a safety expert can check the steps rather than only the answer.

This repository holds the agent, the reward, the tool layer and the training
pipeline. Results are in the paper.

## Demo

<p align="center">
  <img src="docs/assets/assess.gif" width="900"
       alt="One case assessed in PVAtlas: a report filed in the United States arrives with a signal-validation task, PVigil issues a drug-label query and then a FAERS query, receives only the records the date and region of the case allow, writes reasoning steps that each cite the record they rest on, answers, and hands the answer to a safety expert.">
</p>

<p align="center"><sub>One case, start to finish. Run it yourself on the
<a href="https://mims-harvard.github.io/PVigil/">project site</a>.</sub></p>

## Installation

```bash
git clone https://github.com/mims-harvard/PVigil.git
cd PVigil
pip install -e .                  # agent, reward, tools
pip install -e ".[train,eval]"    # + verl, torch, ray for training
```

PVigil acts in PVAtlas and cannot retrieve anything without it. Set one up from
the [PVAtlas repository](https://github.com/mims-harvard/PVAtlas), serve a
checkpoint with vLLM, then:

```bash
cp .env.template .env     # fill in PVATLAS_BASE_URL and PVIGIL_API_BASE
make smoke                # imports, nine query actions, prompt lock, date rule
```

## Quick start

### Ask a question

No options, no fixed format. PVigil queries PVAtlas and answers in prose.

```python
from pvigil.inference import PVigil

agent = PVigil(model="<your-checkpoint>", atlas_url="http://localhost:8010")

result = agent.answer(
    "Is cholestatic hepatitis an expected reaction for amoxicillin-clavulanate?"
)
print(result.answer)
```

### Assess a case

Give it the report and the date it was received. The date is the rule of the
episode: every query then returns only records that existed when the case
arrived.

```python
result = agent.answer(
    "Is the reaction expected for the suspect drug, and what should happen next?",
    case=open("case.txt").read(),
    case_date="2021-03-04",
)

print(result.answer)
for step in result.steps:
    mark = "" if step.supported is not False else "  <- cites a record no query returned"
    print("-", step.text, step.records, mark)
```

`result.steps` is the trace, not a log: each step with the records attached to
it, and `supported`, which is `False` when a step cites a record no query in
that episode returned. That is the check a safety expert makes first.

### Watch it work

```python
for ev in agent.stream(question, case=case, case_date="2021-03-04"):
    if ev.kind == "query":
        print(f"turn {ev.turn}: {ev.action}({ev.arguments})")
    elif ev.kind == "records":
        print(f"turn {ev.turn}: {len(ev.records)} records returned")
    elif ev.kind == "reasoning":
        print(f"turn {ev.turn}: {ev.text}")
```

### Multiple choice

When a task has options, pass them and read `result.option`.

```python
result = agent.answer(
    question,
    options=["Expected", "Unexpected", "Cannot be determined"],
)
result.option      # "A" / "B" / "C", or None when the model did not commit
```

An answer already written in prose can be mapped to options afterwards, which
keeps the assessment free of the options while it is being made:

```python
PVigil.map_to_option(result, ["Expected", "Unexpected", "Cannot be determined"])
```

### Command line

```bash
pvigil --model <ckpt> --case case.txt --case-date 2021-03-04 \
       "Is the reaction expected for the suspect drug?"

pvigil --model <ckpt> --json "..."      # the whole result, including the trace
```

## API reference

### `PVigil(model, base_url=None, atlas_url=None, ...)`

| argument | default | |
|---|---|---|
| `model` | required | the model name as the serving endpoint knows it |
| `base_url` | `PVIGIL_API_BASE`, else `http://localhost:30000/v1` | an OpenAI-compatible endpoint serving that model |
| `atlas_url` | `PVATLAS_BASE_URL` | a running PVAtlas; **required**, and an error rather than a silent fallback |
| `max_turns` | 16 | the turn budget of an episode, the same one RL trains in |
| `temperature`, `top_p` | 0.6, 0.95 | the decoding settings used with queries |
| `max_new_tokens` | 2048 | per turn |
| `concurrency`, `timeout` | 8, 300.0 | in-flight queries, and seconds per episode |

### `agent.answer(question, *, case="", case_date="", options=None, task_name="") -> AnswerResult`

Runs one episode and returns its outcome. `case` is the report narrative, if
there is one. `case_date` is the rule of the episode. `options` makes it a
multiple-choice assessment. `task_name` is recorded on the result and is never
shown to the model.

### `agent.stream(...) -> Iterator[TurnEvent]`

The same episode, yielded turn by turn. Same arguments as `answer`.

### `PVigil.map_to_option(result, options) -> str | None`

Maps a prose answer onto a letter afterwards.

### `AnswerResult`

| field | |
|---|---|
| `answer` | the final answer, as written |
| `option` | the chosen letter, when options were given |
| `steps` | `list[ReasoningStep]`, the reasoning trace |
| `actions` | every query the model issued, with its arguments |
| `records` | every record the queries returned |
| `cited` | every record identifier attached to any step, deduplicated |
| `turns` | turns used |
| `finished` | `False` when the turn limit was reached first |
| `raw` | the unparsed episode |

### `ReasoningStep`

| field | |
|---|---|
| `text` | the step |
| `records` | the identifiers attached to it |
| `supported` | `False` when an identifier no query returned was attached; `None` when unchecked |

### `TurnEvent`

| field | |
|---|---|
| `turn`, `kind` | `kind` is `think`, `reasoning`, `query`, `records` or `answer` |
| `text`, `action`, `arguments`, `records` | filled according to `kind` |

Environment variables are listed in **[guide/configuration.md](guide/configuration.md)**.

## The rules of an episode

Two rules bound every query, and neither is a search option the agent can set.

**Date.** `case_date` is the date the report was received. Every query then
returns only records dated before it: FAERS reports by receipt date, drug
labels by effective date. Without it the agent may cite a label revision that
did not exist when the case arrived. Left empty, the date is read from the case
text if it states one; if it does not, the episode runs ungated and the loop
says so once per run.

**Region.** When the case states its country, a guideline query returns that
region's guidelines together with the international ones from ICH, CIOMS and
WHO. A regional filter never removes the international standards.

The date rule is implemented here, in the released environment. It was not in
the tool layer the reported checkpoint was trained and evaluated against — see
[guide/data.md](guide/data.md).

## Training

```bash
scripts/prepare_data.sh sft  &&  scripts/train_sft.sh      # format
scripts/prepare_data.sh rl   &&  scripts/train_rl.sh       # GRPO in PVAtlas
scripts/run_eval.sh --hf_id <ckpt> --model_key pvigil --questions bench.jsonl
```

Evaluation runs the same agent loop as training, from the same module: the
model chooses every action itself and nothing retrieves on its behalf. Extra
arguments pass through to hydra, so any config value can be overridden on the
command line.

`reward/reward.py` computes the published reward,

```
r = g_format · [ (α_c·s_correct + g_correct·g_valid·α_p·P − β_nr·s_nr) · Q ] − γ_L·L
```

with the weights the paper lists, in `PUBLISHED_WEIGHTS`. There is one set of
weights and no switch to another.

See **[guide/training.md](guide/training.md)** for what each stage does and
**[guide/data.md](guide/data.md)** for what each step expects of its input.

## Data

No data ships with this repository. The case safety report corpus is private;
MedDRA and UMLS are licensed; guideline full text is copyrighted. The code
reaches all of them through PVAtlas over HTTP, so the agent, the reward and the
training loop can be read, modified and tested without any of them. What you
cannot do without them is reproduce the paper's numbers.
See **[guide/data.md](guide/data.md)**.

## Citation

```bibtex
@article{su_pvigil,
  title   = {An AI agent for assessing case safety reports worldwide},
  author  = {Su, Xiaorui and Dai, Michelle and Painter, Jeffery L. and Jin, Ying and Powell, Gregory E. and Ramcharran, Darmendra and Kara, Vijay and Bate, Andrew and Zitnik, Marinka},
  year    = {2026},
  note    = {Preprint. Venue and identifiers to be added on publication.}
}
```

## License

The code in this repository is released under the **MIT License**, Copyright
(c) 2026 Zitnik Lab, Harvard Medical School. The full text is in
[LICENSE](LICENSE). In short: you may use, copy, modify, merge, publish,
distribute, sublicense and sell copies of the software, provided the copyright
notice and the permission notice are included in all copies or substantial
portions of it. The software is provided "as is", without warranty of any kind.

The MIT License covers this source code and nothing else. It grants no rights
to anything the code can reach:

| | |
|---|---|
| Case safety reports | private, held under a data use agreement, not distributed here |
| MedDRA | licensed from the MSSO; obtain your own licence |
| UMLS | licensed from the US National Library of Medicine |
| Guideline full text | copyright of the issuing organization; not redistributable |
| Drug labels, FAERS | public sources, queried live through their own APIs and subject to their terms |
| Model weights | released separately, under their own terms |

PVigil is research software. It is not a medical device, it has no regulatory
clearance, and it has not been validated for use in drug safety practice.

## Acknowledgements

PVigil is trained with [verl](https://github.com/volcengine/verl) and built on
[Qwen3](https://github.com/QwenLM/Qwen3). Retrieval in PVAtlas uses
[MedCPT](https://github.com/ncbi/MedCPT) and [FAISS](https://github.com/facebookresearch/faiss).
The environment reads from openFDA, DailyMed, RxNorm, UMLS and MedDRA, and from
the guidelines of the organizations listed in the paper. We thank the
maintainers of these resources.
