# PVigil

**An AI agent for assessing case safety reports worldwide**

[![Website](https://img.shields.io/badge/Website-PVigil-2ea44f)](https://mims-harvard.github.io/PVigil/)
[![Arxiv](https://img.shields.io/badge/Arxiv-paper-red)](#)
[![Code](https://img.shields.io/badge/Code-PVigil-8B5CF6)](https://github.com/mims-harvard/PVigil)
[![PVAtlas](https://img.shields.io/badge/Environment-PVAtlas-0EA5E9)](https://github.com/mims-harvard/PVAtlas)

Drug safety review is reading under a deadline: a case arrives, and someone has to decide whether
the reaction is listed on the label, whether the case is serious, whether it must be reported
within fifteen days, and whether the records settle the question at all. PVigil does that as an
agent. It queries [PVAtlas](https://github.com/mims-harvard/PVAtlas) for guidelines, labels,
earlier reports and MedDRA terms, attaches to each reasoning step the record that supports it,
and leaves the case open when the records cannot decide it.

---

## Installation

```bash
pip install "git+https://github.com/mims-harvard/PVigil.git"
```

For training and the reward verifiers:

```bash
pip install "pvigil[train] @ git+https://github.com/mims-harvard/PVigil.git"
```

PVigil answers through PVAtlas, so a PVAtlas server has to be reachable. See
[its README](https://github.com/mims-harvard/PVAtlas) for how to stand one up.

## Quick start

### Ask a question

No options and no fixed format. PVigil queries PVAtlas and answers in prose.

```python
from pvigil.inference import PVigil

agent = PVigil(model="<your-checkpoint>", atlas_url="http://localhost:8010")

result = agent.answer(
    "Is cholestatic hepatitis an expected reaction for amoxicillin-clavulanate?"
)
print(result.answer)
```

### Assess a case

Give it the report and the date it was received. That date is the rule of the episode: every
query then returns only the records that existed when the case arrived.

```python
result = agent.answer(
    "Is the reaction expected for the suspect drug, and what should happen next?",
    case=open("case.txt").read(),
    case_date="2021-03-04",
)

print(result.answer)
for step in result.steps:
    flag = "" if step.supported is not False else "   <- cites a record no query returned"
    print(f"  {step.text}")
    print(f"      {step.records}{flag}")
```

`result.steps` is the trace, not a log: each step with the records attached to it, and
`supported`, which is `False` when a step cites a record no query in that episode returned. That
is the check a safety expert makes first.

### Watch it work

```python
for ev in agent.stream(question, case=case, case_date="2021-03-04"):
    if ev.kind == "query":
        print(f"  turn {ev.turn}: {ev.action}({ev.arguments})")
    elif ev.kind == "records":
        print(f"  turn {ev.turn}: {len(ev.records)} records returned")
    elif ev.kind == "reasoning":
        print(f"  turn {ev.turn}: {ev.text}")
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

An answer written in prose can be mapped to options afterwards, which keeps the assessment free
of the options while it is being made:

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

### `PVigil`

| method | purpose |
| --- | --- |
| `answer(question, …)` | run one episode and return an `AnswerResult` |
| `stream(question, …)` | the same episode, yielding events as they happen |
| `map_to_option(result, options)` | map a prose answer onto a set of options |

### `AnswerResult`

| field | description |
| --- | --- |
| `answer` | the assessment, in prose |
| `option` | the chosen option, or `None` when the model did not commit |
| `steps` | the reasoning steps, each with its attached records |
| `records` | every record any query returned in the episode |
| `queries` | the actions taken, in order |

### `Step`

| field | description |
| --- | --- |
| `text` | the reasoning step |
| `records` | the reference identifiers attached to it |
| `supported` | `False` when a record was not returned by any query this episode |

## The rules of an episode

Two rules hold for every query, and PVAtlas applies both — PVigil passes neither.

**Date.** No query returns a record dated after the case. A label revised in 2023 is not
available for a case received in March 2021, and neither are the reports received since.

**Region.** A guideline query keeps the guidelines of the region of the case together with the
ones tagged global, which come from ICH, CIOMS and WHO. The local rules are added; the
international ones are never removed.

An assessment justified by a label revision published after the case reads as well-grounded.
That is the way of being wrong that is hardest to see, which is why the rule sits in the
environment and not in the prompt.

## Evaluation

PVBench holds 27,216 assessment tasks built from case safety reports received between 2020 and
2022, covering 21 activities across case management, medical review, signal management and risk
management. Every model that can call tools is evaluated in the same agent loop with the same
nine actions.

| | PV Operations | PV Sciences |
| --- | --- | --- |
| **PVigil-8B** | **81.1** | **85.1** |
| GPT-5.4 | 71.3 | 77.0 |
| Qwen3.5-122B | 65.8 | 70.5 |
| Qwen3-8B (the backbone) | 49.1 | 60.5 |

Macro-averaged accuracy over the activities in each group. The per-activity figures, the results
by continent and by patient population, and the citation measures are on the
[website](https://mims-harvard.github.io/PVigil/).

## Training

| stage | what it does |
| --- | --- |
| SFT | teaches the format: when to query, what to attach to a step, how to answer |
| RL | teaches the substance, with GRPO against the verifiers in `src/pvigil/reward/` |

```bash
bash scripts/sft.sh    configs/sft/qwen3_8b.yaml
bash scripts/grpo.sh   configs/rl/grpo.yaml
```

The reward is a weighted mean of eight verifier scores, each in `[0, 1]`: five check that a
record supports the step it is attached to, two check that the trace leads to the answer, and one
checks the queries. `src/pvigil/reward/reward.py` holds the weights, and they are the ones
reported in the paper.

## Repository layout

| path | what is in it |
| --- | --- |
| `src/pvigil/inference/` | the agent loop, the client and the CLI |
| `src/pvigil/reward/` | the eight verifiers and their weights |
| `src/pvigil/train/` | the SFT and GRPO entry points |
| `configs/` | the training configurations |
| `scripts/` | the launchers |
| `guide/` | the written guide to the agent, the reward and the episode rules |
| `docs/` | the project website |

## Data and weights

PVBench is built from a case safety report database held under a data use agreement, so neither
the database nor the benchmark is in this repository. MedDRA and UMLS are licensed from the MSSO
and the NLM. Model weights are not released.

## Citation

```bibtex
@article{su2026pvigil,
  title   = {An AI agent for assessing case safety reports worldwide},
  author  = {Su, Xiaorui and Dai, Michelle and Painter, Jeffery L. and Jin, Ying
             and Powell, Gregory E. and Ramcharran, Darmendra and Kara, Vijay
             and Bate, Andrew and Zitnik, Marinka},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

MIT, Copyright © 2026 Zitnik Lab, Harvard Medical School.

PVigil is research software. It is not a medical device, it has no regulatory clearance, and it
has not been validated for use in drug safety practice. Nothing it produces is a regulatory
submission or a clinical decision.

## Acknowledgements

Guidance comes from ICH, CIOMS, WHO and the national regulators that publish it. The backbone is
Qwen3-8B. Training uses verl for GRPO, and retrieval in PVAtlas uses MedCPT and FAISS.
