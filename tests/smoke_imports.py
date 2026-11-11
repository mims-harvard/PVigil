"""Import smoke test.

verl, ray and torch are only available inside the training container, so they
are stubbed here. That is deliberate: this test is not checking verl, it is
checking that OUR modules import cleanly -- every relative import resolves at
runtime, the renames left no dangling reference, and the prompt md5 guard
passes. Run it anywhere, with no GPU and no services:

    python3 tests/smoke_imports.py
"""
import sys, types, os, re, pathlib, importlib.machinery

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

def stub(name, **attrs):
    """Create a stub module. Names set explicitly keep real behaviour; anything
    else resolves to _Any via module __getattr__, so a new symbol appearing in
    verl does not make this test fail for the wrong reason."""
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        if sub not in sys.modules:
            m = types.ModuleType(sub)
            m.__path__ = []          # make it a package so submodules can be added
            # Some libraries introspect __spec__ (transformers does), and a
            # module without one raises instead of simply being absent.
            m.__spec__ = importlib.machinery.ModuleSpec(sub, None, is_package=True)
            m.__getattr__ = lambda n, _m=sub: (
                _Any if n[:1].isupper() else _Any())
            sys.modules[sub] = m
    mod = sys.modules[name]
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod

class _Any:
    """Stands in for any class the real library would export. Subclassable, so
    a module under test can inherit from it."""
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return self
    def __getattr__(self, n): return _Any()

def _passthrough(fn=None, *a, **k):
    if callable(fn): return fn
    return lambda f: f

# --- stub third-party libraries that are not needed to check OUR imports -----
# Only stubbed when genuinely absent, so a real install is always preferred.
for _lib in ("pandas", "pyarrow", "pyarrow.parquet"):
    try:
        __import__(_lib)
    except ImportError:
        stub(_lib)

# --- stub the training stack -------------------------------------------------
stub("ray", remote=_passthrough, get=lambda *a, **k: None, put=lambda *a, **k: None)
stub("verl")
stub("verl.experimental")
stub("verl.experimental.agent_loop")
stub("verl.experimental.agent_loop.agent_loop",
     AgentLoopBase=_Any, AgentLoopOutput=_Any, AgentLoopMetrics=_Any,
     register=_passthrough, _agent_loop_registry={})
stub("verl.experimental.agent_loop.tool_parser", ToolParser=_Any, FunctionCall=_Any)
stub("verl.tools"); stub("verl.tools.base_tool", BaseTool=_Any)
stub("verl.tools.schemas", OpenAIFunctionToolSchema=_Any, ToolResponse=_Any)
stub("verl.tools.utils"); stub("verl.tools.utils.tool_registry",
                               initialize_tools_from_config=lambda *a, **k: [])
stub("verl.utils"); stub("verl.utils.rollout_trace", rollout_trace_op=_passthrough)
stub("verl.workers"); stub("verl.workers.config", FSDPOptimizerConfig=_Any,
                           AgentLoopConfig=_Any, CustomAsyncServerConfig=_Any)

failures, checked = [], 0

def check(label, fn):
    global checked
    checked += 1
    try:
        fn()
        print(f"  ok    {label}")
    except Exception as e:
        failures.append((label, f"{type(e).__name__}: {e}"))
        print(f"  FAIL  {label}\n          {type(e).__name__}: {e}")

print("importing pvigil modules (verl/ray stubbed)")

def _agent():
    import pvigil.agent.loop as L
    assert hasattr(L, "PVigilAgentLoop"), "PVigilAgentLoop missing after rename"
    assert not [n for n in vars(L) if re.search(r"[Vv][0-9]+$", n)], \
        "a run-numbered name is still exported from the agent loop"
    # One system prompt, not two: the loop must not carry a copy of its own.
    from pvigil.agent.prompts import SYSTEM_PROMPT
    assert L.DEFAULT_SYSTEM_PROMPT is SYSTEM_PROMPT, \
        "the loop is not using pvigil.agent.prompts.SYSTEM_PROMPT"
    # build_prompt is a public builder and nothing called it, so a stale
    # .format() on a prompt that holds JSON braces sat here raising KeyError.
    msgs = L.PVigilAgentLoop.build_prompt("Is this reaction expected?")
    assert [m["role"] for m in msgs] == ["system", "user"], msgs
    assert msgs[0]["content"] == SYSTEM_PROMPT
check("pvigil.agent.loop  ->  PVigilAgentLoop", _agent)

def _prompts():
    from pvigil.agent import SYSTEM_PROMPT, TOOL_CALL_RE
    assert len(SYSTEM_PROMPT) > 1000, f"system prompt is only {len(SYSTEM_PROMPT)} chars"
    for tag in ("<think>", "<reasoning>", "<evidence>", "<answer>"):
        assert tag in SYSTEM_PROMPT, f"{tag} absent from the system prompt"
check("pvigil.agent.prompts  (md5 guard + the five blocks)", _prompts)

check("pvigil.agent.kg_text", lambda: __import__("pvigil.agent.kg_text"))

def _tools():
    import pvigil.tools.query_actions as T
    assert hasattr(T, "PVAtlasQueryTool"), "PVAtlasQueryTool missing after rename"
    assert not [n for n in vars(T) if re.search(r"[Vv][0-9]+", n) and n[0].isupper()], \
        "a run-numbered name is still exported from the tool module"
check("pvigil.tools.query_actions  ->  PVAtlasQueryTool", _tools)

check("pvigil.tools.query_meddra", lambda: __import__("pvigil.tools.query_meddra"))

def _atlas():
    from pvigil.atlas import PVAtlasClient
    c = PVAtlasClient("http://localhost:9")        # constructed, never called
    assert hasattr(c, "retrieve_section")
check("pvigil.atlas.client", _atlas)

def _reward():
    from pvigil.reward import compute_score
    assert callable(compute_score)
check("pvigil.reward  ->  compute_score", _reward)

def _stub_raises():
    from pvigil.reward.verl_hook import compute_score as stub_fn
    try:
        stub_fn()
    except RuntimeError:
        return
    raise AssertionError("verl_hook.compute_score should raise, it returned")
check("pvigil.reward.verl_hook raises when called", _stub_raises)


def _published_reward():
    """The reward is the published equation, so the published equation is what
    is checked: the four values of the format gate, the weights named in the
    paper, and the two properties the equation exists to enforce -- no answer
    scores zero whatever else happened, and a citation the episode never
    retrieved earns no verifier score."""
    from pvigil.reward.reward import (PUBLISHED_WEIGHTS, DEFAULT_WEIGHTS,
                                      format_gate, length_overrun)
    from pvigil.reward import compute_score

    w = PUBLISHED_WEIGHTS
    assert (w["alpha_correctness"], w["alpha_process_total"],
            w["beta_no_retrieval"], w["gamma_length"]) == (1.5, 1.5, 0.3, 0.1)
    assert w["alpha_process_verification"] == 1.0 and w["alpha_stepwise_groundedness"] == 0.8
    assert w["alpha_coherence"] == 0.6 and w["alpha_evidence_utilization"] == 0.6
    assert w["alpha_evidence_relevance"] == 0.5 and w["alpha_citation_breadth"] == 0.25
    assert w["alpha_cited_tool_diversity"] == 0.1 and w["alpha_query_quality"] == 0.2
    # one set of weights, and it is the paper's
    assert DEFAULT_WEIGHTS is PUBLISHED_WEIGHTS

    g = lambda ft, n, p: format_gate({"full_trace": ft, "num_tool_calls": n, "predicted": p})
    assert g("", 0, "") == 0.0
    assert g("<answer>A</answer>", 0, "A") == 0.1
    assert g("<reasoning>x</reasoning><answer>A</answer>", 0, "A") == 0.5
    assert g("<reasoning>x</reasoning><answer>A</answer>", 2, "A") == 1.0
    assert length_overrun({"full_trace": "<reasoning>" + "w " * 100 + "</reasoning>"}) == 0.0

    ev = [{"ref_id": "L1", "source": "drug_label"}]
    blocks = [
        {"type": "think", "content": "plan", "start": 0},
        {"type": "search", "content": '{"name":"search_drug_label"}', "start": 1},
        {"type": "reasoning", "content": "The label lists this reaction as expected.", "start": 2},
        {"type": "evidence", "content": '<item ref_id="L1"/>', "start": 3, "items": ev},
        {"type": "answer", "content": "The correct answer is A", "start": 4},
    ]
    trace = {
        "blocks": blocks,
        "reasoning_cite_pairs": [{"reasoning_text": blocks[2]["content"],
                                  "cite_text": blocks[3]["content"], "ref_ids": ["L1"],
                                  "reasoning_block_index": 2, "evidence_block_index": 3,
                                  "visible_search_count": 1}],
        "retrieved_evidence": [{"search_id": 1, "tool": "search_drug_label", "params": {},
                                "evidence_text": "[L1] expected reaction"}],
        "search_count": 1, "answer_output": "The correct answer is A", "ground_truth": "A",
    }
    import copy
    right = compute_score("x", "", {"correct_answer": "A"},
                          {"_trace": copy.deepcopy(trace), "question": "q"})
    wrong = compute_score("x", "", {"correct_answer": "B"},
                          {"_trace": copy.deepcopy(trace), "question": "q"})
    assert right["score"] > wrong["score"], (right["score"], wrong["score"])

    no_answer = copy.deepcopy(trace)
    no_answer["blocks"] = [b for b in blocks if b["type"] != "answer"]
    no_answer["answer_output"] = ""
    out = compute_score("x", "", {"correct_answer": "A"},
                        {"_trace": no_answer, "question": "q"})
    assert out["score"] == 0.0 and out["format_gate"] == 0.0, out

    dangling = copy.deepcopy(trace)
    for b in dangling["blocks"]:
        if b["type"] == "evidence":
            b["items"] = [{"ref_id": "G9", "source": "guideline"}]
    dangling["reasoning_cite_pairs"][0]["ref_ids"] = ["G9"]
    out = compute_score("x", "", {"correct_answer": "A"},
                        {"_trace": dangling, "question": "q"})
    assert out["faithfulness"] == 0.0, out
    assert out["score"] < right["score"], (out["score"], right["score"])
check("the reward is the published equation", _published_reward)

def _data_modules():
    """The dataset builders were the blind spot: nothing imported them, so a
    broken import there survived every other check."""
    import importlib
    for m in ("pvigil.data.tool_schemas", "pvigil.data.filter_episodes",
              "pvigil.data.build_sft_dataset", "pvigil.data.build_rl_dataset"):
        importlib.import_module(m)
check("pvigil.data.*  (every dataset builder)", _data_modules)

def _date_rule():
    """The date rule of the episode: no query may return a record dated after
    the case. The part that is easy to get wrong is the cache -- a key that
    ignores the cutoff serves a later episode's result to an earlier one and
    undoes the gate without any error."""
    from pvigil.tools import query_actions as qa
    tok = qa.set_as_of_date("2021-03-04")
    try:
        assert qa.get_as_of_date() == "20210304", qa.get_as_of_date()
        clause = qa._faers_date_clause('patient.drug:"x"')
        assert clause.endswith("+AND+receivedate:[19000101+TO+20210304]"), clause
        assert qa._faers_date_clause("") == "receivedate:[19000101+TO+20210304]"
        assert qa._label_is_within_cutoff({"effective_time": "20200101"})
        assert not qa._label_is_within_cutoff({"effective_time": "20220101"})
        assert qa._label_is_within_cutoff({})          # unknown date is kept
    finally:
        qa.reset_as_of_date(tok)
    assert qa.get_as_of_date() == ""
    assert qa._faers_date_clause("a") == "a"           # no rule, no bound

    from pvigil.inference.loop import _tool_cache_key, _infer_case_date
    a = _tool_cache_key("search_drug_label", {"drug": "warfarin"}, "20210304")
    b = _tool_cache_key("search_drug_label", {"drug": "warfarin"}, "20190101")
    assert a != b, "the tool cache key ignores the date rule"
    assert _infer_case_date("Case date: 2021-03-04\nPatient ...") == "2021-03-04"
check("the date rule gates queries and the caches", _date_rule)

def _tool_schemas_from_config():
    from pvigil.data.tool_schemas import load_tool_schemas
    schemas = load_tool_schemas(ROOT / "configs" / "tools.yaml")
    assert len(schemas) == 9, f"expected nine tool schemas, got {len(schemas)}"
check("dataset builders read the same nine tools the agent gets", _tool_schemas_from_config)

def _inference():
    import pvigil.inference.loop as LP
    from pvigil.inference import PVigil, AnswerResult, ReasoningStep
    assert hasattr(LP, "run_episode"), "run_episode missing"
    assert hasattr(LP, "extract_tool_call") and hasattr(LP, "execute_tool_call")
    # The loop must offer the nine actions from the config, not its old inline five.
    names = sorted(t["function"]["name"] for t in LP.TOOL_SCHEMAS)
    assert len(names) == 9, f"the loop offers {len(names)} actions, not nine: {names}"
    assert "search_drug_label" in names, f"action names look stale: {names}"
    # And the same prompt as training, not a second inline copy.
    from pvigil.agent import SYSTEM_PROMPT
    assert LP.SYSTEM_PROMPT is SYSTEM_PROMPT, "the loop uses its own system prompt"
check("pvigil.inference.loop  (nine actions, shared prompt)", _inference)

def _parse_trace():
    from pvigil.inference.agent import parse_trace
    trace = (
        "<think>planning</think>"
        '<reasoning>Onset was 6 weeks after start.</reasoning>'
        '<evidence><item ref_id="G1" source="guideline"/></evidence>'
        '<reasoning>The label lists cholestatic hepatitis.</reasoning>'
        '<evidence><item ref_id="L7" source="label"/><item ref_id="GHOST"/></evidence>'
        "<answer>Expected.</answer>"
    )
    steps = parse_trace(trace, returned_ids=["G1", "L7"])
    assert len(steps) == 2, f"expected 2 steps, got {len(steps)}"
    assert steps[0].records == ["G1"] and steps[0].supported is True
    assert steps[1].records == ["L7", "GHOST"]
    assert steps[1].supported is False, "a record no query returned must not pass"
check("reasoning trace parses into (step, records) pairs", _parse_trace)

def _cli():
    import pvigil.__main__ as M
    assert callable(M.main)
check("python -m pvigil", _cli)

def _tool_config_class():
    """configs/tools.yaml names a class by path; resolve every one of them."""
    import yaml, importlib, re
    txt = (ROOT / "configs" / "tools.yaml").read_text()
    names = set(re.findall(r'class_name:\s*"([\w.]+)"', txt))
    assert names, "no class_name found in configs/tools.yaml"
    for n in names:
        mod, cls = n.rsplit(".", 1)
        m = importlib.import_module(mod)
        assert hasattr(m, cls), f"{n} -> module imports but class {cls} is absent"
check("configs/tools.yaml class paths resolve", _tool_config_class)

def _nine_actions():
    import re
    txt = (ROOT / "configs" / "tools.yaml").read_text()
    names = sorted(set(re.findall(r'name:\s*"([a-z_]+)"', txt)))
    assert len(names) == 9, f"the paper says nine query actions; config has {len(names)}: {names}"
check("configs/tools.yaml declares exactly nine query actions", _nine_actions)

def _agent_loop_target():
    import yaml, importlib
    entries = yaml.safe_load((ROOT / "configs" / "agent_loops.yaml").read_text())
    for e in entries:
        mod, cls = e["_target_"].rsplit(".", 1)
        assert hasattr(importlib.import_module(mod), cls), f"{e['_target_']} unresolvable"
check("configs/agent_loops.yaml _target_ resolves", _agent_loop_target)

print()
if failures:
    print(f"{len(failures)}/{checked} FAILED")
    for l, e in failures: print(f"  {l}\n    {e}")
    sys.exit(1)
print(f"all {checked} import checks passed (verl/ray stubbed)")
