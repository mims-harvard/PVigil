# PVigil

**An AI agent with verifiable reasoning for global monitoring of drug safety**

[![Website](https://img.shields.io/badge/Website-PVigil-2ea44f)](https://mims-harvard.github.io/PVigil/)
[![alphaXiv](https://img.shields.io/badge/alphaXiv-paper-red)](https://www.alphaxiv.org/abs/2612.pvigil-verifiable-drug-safety-monitoring)
[![Code](https://img.shields.io/badge/Code-PVigil-8B5CF6)](https://github.com/mims-harvard/PVigil)
[![PVAtlas](https://img.shields.io/badge/Environment-PVAtlas-0EA5E9)](https://github.com/mims-harvard/PVAtlas)

<p align="center">
  <img src="docs/assets/how_pvigil_works.gif" alt="PVigil assesses one case safety report in PVAtlas" width="860">
</p>
<p align="center"><sub>PVigil assesses a fictitious case safety report in PVAtlas. The same animation is on the PVigil website.</sub></p>

PVigil is an AI agent for global monitoring of drug safety that learns from the verification of
each of its reasoning steps. It assesses individual case safety reports (ICSRs) by navigating
[PVAtlas](https://github.com/mims-harvard/PVAtlas), a data environment of drug safety practice.
In each turn, PVigil writes a reasoning step, cites the records that
support it and takes one action, either one of nine query actions, such as a search for prior
cases, a drug label or a guideline, or the final answer. PVigil gives an answer or keeps the case
open for a safety expert when the returned records are insufficient to decide the case.

PVigil is a research tool. Its use in regulatory or clinical decisions in drug safety requires further validation.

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

Give PVigil the case and the date on which it was received. Every query then returns only the
records dated before the case.

```python
result = agent.answer(
    "Is the reaction expected for the suspect drug, and what should happen next?",
    case=open("case.txt").read(),
    case_date="2021-03-04",
)

print(result.answer)
for step in result.steps:
    flag = "" if step.supported is not False else "   <- attaches a record that no query returned"
    print(f"  {step.text}")
    print(f"      {step.records}{flag}")
```

`result.steps` is the reasoning trace. Each step comes with the records attached to it and with
`supported`, which is `False` when a step attaches a record that no query in that episode
returned. This is the first check of the verifiers.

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

PVAtlas answers each query under rules set by the date and the region of the case.

**Date.** Each query returns only the records dated before the case. A drug label revised in 2023
is not returned for a case received in March 2021, and neither are the cases received later.

**Region.** PVigil passes the region of the case with each guideline query. The query returns the
guidelines of that region together with the global guidelines of ICH, CIOMS and WHO. When a case
does not state its country, the query searches all guidelines.

Under these rules, PVigil sees only the records that a safety expert in the region of the case
could consult at the date of the case, in training and in evaluation.

## Evaluation

PVBench comprises 27,216 assessment tasks from ICSRs received from 2020 to 2022, after all cases
used in training. The assessment tasks belong to 21 tasks, 7 operational and 14 scientific, in
the four stages of case management, medical review, signal management and risk management. All
models with an interface for function calls acted in PVAtlas with the same nine query actions
and the same agent loop as PVigil.

| | Operational tasks | Scientific tasks |
| --- | --- | --- |
| **PVigil** | **81.1** | **85.1** |
| GPT-5.4 | 71.6 | 77.1 |
| Qwen3.5-122B | 66.0 | 70.5 |
| Qwen3-8B (the base model) | 49.1 | 60.5 |

The values are mean accuracies over the tasks of each group. The accuracy on each task, the
results by continent and by patient population at high risk, and the citation measures are on
the [website](https://mims-harvard.github.io/PVigil/).

## Training

| stage | what it does |
| --- | --- |
| SFT | PVigil learns how to act in PVAtlas, that is, to query records, write reasoning steps, attach records and give an answer |
| RL | PVigil learns which records to query and how to draw conclusions from the returned records, by GRPO with the verifiers in `src/pvigil/reward/` |

```bash
bash scripts/train_sft.sh
bash scripts/train_rl.sh
```

The reward has two parts, one for a correct final answer and one from the verifiers for the
reasoning steps. The second part is the weighted mean of eight verifier scores, each in `[0, 1]`.
Five scores check whether the attached records support the reasoning steps, two check how much
of the reasoning trace leads to the answer and one checks the queries. `src/pvigil/reward/reward.py`
holds the weights, which are the ones reported in the paper.

## Repository layout

| path | what is in it |
| --- | --- |
| `src/pvigil/inference/` | the agent loop, the client and the CLI |
| `src/pvigil/reward/` | the eight verifier scores and their weights |
| `src/pvigil/data/` | the scripts that build the SFT and RL datasets |
| `configs/` | the training configurations |
| `scripts/` | the scripts for data preparation, SFT, RL and evaluation |
| `guide/` | the written guide to configuration, data and training |
| `docs/` | the project website |

## Data and weights

The ICSRs were obtained from a marketing authorization holder under a data use agreement and are
not publicly available. PVBench is built from these ICSRs and is not publicly available. MedDRA
and UMLS are available under license from the MSSO and the NLM. Model weights are not released
because the model was trained on confidential case reports.

## Citation

```bibtex
@misc{2612.pvigil-verifiable-drug-safety-monitoring,
      title={An AI Agent With Verifiable Reasoning for Global Monitoring of Drug Safety},
      author={Xiaorui Su and Michelle Dai and Jeffery L. Painter and Ying Jin and Gregory E. Powell and Darmendra Ramcharran and Vijay Kara and Andrew Bate and Marinka Zitnik},
      year={2026},
      publisher={alphaXiv},
      url={https://www.alphaxiv.org/abs/2612.pvigil-verifiable-drug-safety-monitoring},
}
```

## License

MIT, Copyright © 2026 Zitnik Lab, Harvard Medical School.

PVigil is research software. It is not a medical device, it has no regulatory clearance, and it
has not been validated for use in drug safety practice. Nothing it produces is a regulatory
submission or a clinical decision.

## Acknowledgements

The guidelines come from ICH, CIOMS, WHO and the regional and national organizations that
publish them. The base model is Qwen3-8B. Training uses verl for GRPO, and retrieval in PVAtlas uses MedCPT and FAISS. The drug safety graph in PVAtlas comes from OptimusKG, version 0.37.0.
