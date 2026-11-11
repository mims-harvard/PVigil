#!/usr/bin/env python3
"""Accept or reject one teacher episode for supervised fine-tuning.

The generator's `passes_quality_filter` is COARSE: answer-extracted, >=1 tool
call, >=1 <reasoning> block, no premature letter leak, length/truncation bounds.
It does NOT verify the trace conforms to our actual training DESIGN:

  ACTIONS  every <tool_call> must name one of the nine query actions, parse as JSON
           {"name","arguments"}, carry the tool's REQUIRED argument(s), and use
           only that tool's allowed parameters. No malformed/dangling tags.
  FORMAT   the 5-tag structure must be present and well-formed:
           <think> .. </think>, <tool_call> .. </tool_call>, <reasoning> .. </reasoning>,
           <evidence> .. </evidence>, <answer> .. </answer>, with <answer> in the
           FINAL assistant turn (clean termination — the committed output).
  GROUND   every ref_id="X" used in reasoning resolves to a bracketed [X] id that
           appears in some tool_call's evidence_text (no dangling citations).
  TURNS    messages = system, then strictly alternating user/assistant, tool
           outputs delivered as USER turns, last turn = assistant.

`passes_design_filter(record, spec)` returns (ok, reasons). Use ALONGSIDE the
generator's passes_quality_filter (which still owns leak/length/truncation).

Tool names, required arguments and allowed properties are loaded from
configs/tools.yaml at runtime via load_tool_spec(), so this file cannot drift
away from the actions the environment actually serves.

NOTE: this validates STRUCTURE only — tool names, JSON shape, argument KEYS, tag
presence, ref_id graph. It never inspects question/case content or argument values.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# ── tag regexes (closed pairs, DOTALL) ──────────────────────────────────────
_CLOSED = {t: re.compile(rf"<{t}>(.*?)</{t}>", re.DOTALL)
           for t in ("think", "tool_call", "reasoning", "evidence", "answer")}
_OPEN_TC = re.compile(r"<tool_call>")
_CLOSE_TC = re.compile(r"</tool_call>")
_REF_ID = re.compile(r'ref_id="([^"]+)"')
_BRACKET_ID = re.compile(r"\[([^\]\s][^\]]*?)\]")

# The one tool config in the repository. Pointing this at a private copy is how
# the validator and the served actions drift apart, so it resolves the same way
# the dataset builders do.
from .tool_schemas import TOOL_CONFIG_YAML as DEFAULT_TOOL_YAML


def load_tool_spec(yaml_path: Path | str = DEFAULT_TOOL_YAML) -> dict:
    """-> {tool_name: {'required': set, 'allowed': set}} for the nine query actions."""
    import yaml
    cfg = yaml.safe_load(open(yaml_path)) or {}
    spec = {}
    for e in cfg.get("tools", []) or []:
        ts = e.get("tool_schema", {})
        if ts.get("type") != "function":
            continue
        fn = ts["function"]
        p = fn.get("parameters", {}) or {}
        spec[fn["name"]] = {
            "required": set(p.get("required", []) or []),
            "allowed": set((p.get("properties") or {}).keys()),
        }
    if len(spec) != 9:
        # not fatal, but worth surfacing — design assumes the nine query actions
        print(f"[warn] expected 9 tools, loaded {len(spec)}: {sorted(spec)}")
    return spec


def _assistant_turns(messages: list) -> list:
    return [m.get("content", "") or "" for m in messages if m.get("role") == "assistant"]


# ── Normalization: make GPT's tool-call text conform to our design ───────────
# GPT-4.1-mini emits two non-conforming-but-recoverable shapes that we rewrite
# BEFORE filtering so the trainer never sees them:
#   (a) multi_tool_use.parallel wrapper: {"name":"multi_tool_use.parallel",
#       "arguments":{"tool_uses":[{"recipient_name":"functions.X","parameters":{...}}]}}
#       -> expanded into one individual <tool_call>{"name":"X","arguments":{...}}</tool_call>
#       per sub-use (our design = individual sequential calls over the 9 tools).
#   (b) "functions." name prefix: {"name":"functions.X",...} -> {"name":"X",...}.
# Anything not matching these (None name, wrong name, empty wrapper, non-JSON) is
# left untouched so the design filter rejects it.
_TC_BLOCK_FULL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _strip_fn_prefix(name):
    return name.split(".", 1)[1] if isinstance(name, str) and name.startswith("functions.") else name


def _normalize_block(m: "re.Match") -> str:
    inner = m.group(1).strip()
    try:
        obj = json.loads(inner)
    except Exception:
        return m.group(0)                      # leave; filter catches non-JSON
    name = obj.get("name")
    if name == "multi_tool_use.parallel":
        args = obj.get("arguments")
        uses = args.get("tool_uses") if isinstance(args, dict) else None
        if not (isinstance(uses, list) and uses):
            return m.group(0)                  # empty wrapper -> let filter reject
        out = []
        for u in uses:
            if not isinstance(u, dict):
                return m.group(0)
            rn = _strip_fn_prefix(u.get("recipient_name") or u.get("name") or "")
            params = u.get("parameters")
            if params is None:
                params = u.get("arguments") or {}
            out.append("<tool_call>" + json.dumps({"name": rn, "arguments": params},
                                                  ensure_ascii=False) + "</tool_call>")
        return "\n".join(out)
    if isinstance(name, str) and name.startswith("functions."):
        obj["name"] = _strip_fn_prefix(name)
        return "<tool_call>" + json.dumps(obj, ensure_ascii=False) + "</tool_call>"
    return m.group(0)


def normalize_record(rec: dict) -> tuple[dict, bool]:
    """In-place rewrite of assistant tool-call text to our design. -> (rec, changed)."""
    changed = False
    for m in rec.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        c = m.get("content", "") or ""
        nc = _TC_BLOCK_FULL.sub(_normalize_block, c)
        if nc != c:
            m["content"] = nc
            changed = True
    return rec, changed


def passes_design_filter(rec: dict, spec: dict) -> tuple[bool, list]:
    """Validate one episode against the turn format and the action space.

    Returns (ok, reasons). ok == (reasons == []).
    """
    reasons: list = []
    messages = rec.get("messages") or []
    if not messages:
        return False, ["no_messages"]

    # ── TURNS: structure / alternation ──────────────────────────────────────
    roles = [m.get("role") for m in messages]
    if any(r not in ("system", "user", "assistant") for r in roles):
        reasons.append("bad_role")
    if roles[0] != "system":
        reasons.append("no_system_first")
    if roles[-1] != "assistant":
        reasons.append("not_assistant_last")
    # after the leading system turn, user/assistant must strictly alternate
    body = roles[1:]
    if any(body[i] == body[i + 1] for i in range(len(body) - 1)):
        reasons.append("non_alternating_turns")

    asst = _assistant_turns(messages)
    full = "\n".join(asst)

    # ── FORMAT: 5 tags present & closed ─────────────────────────────────────
    for tag in ("think", "tool_call", "reasoning", "evidence", "answer"):
        if not _CLOSED[tag].search(full):
            reasons.append(f"missing_{tag}")

    # <answer> must be the committed output → in the FINAL assistant turn
    if asst and not _CLOSED["answer"].search(asst[-1]):
        reasons.append("answer_not_in_final_turn")
    if not rec.get("predicted"):
        reasons.append("no_answer_extracted")

    # ── ACTIONS: every <tool_call> well-formed + design-valid ───────────────
    n_open, n_close = len(_OPEN_TC.findall(full)), len(_CLOSE_TC.findall(full))
    if n_open != n_close:
        reasons.append("unbalanced_tool_call_tags")
    blocks = _CLOSED["tool_call"].findall(full)
    if not blocks:
        reasons.append("no_tool_call_block")
    n_valid = 0
    for blk in blocks:
        try:
            obj = json.loads(blk.strip())
        except Exception:
            reasons.append("tool_call_not_json")
            continue
        name = obj.get("name")
        args = obj.get("arguments")
        if name not in spec:
            reasons.append("unknown_action")           # hallucinated / wrong tool name
            continue
        if not isinstance(args, dict):
            reasons.append("args_not_dict")
            continue
        s = spec[name]
        if not s["required"].issubset(args.keys()):
            reasons.append("missing_required_arg")
            continue
        if not set(args.keys()).issubset(s["allowed"]):
            reasons.append("unexpected_arg")
            continue
        n_valid += 1
    if blocks and n_valid == 0:
        reasons.append("no_valid_action")
    # all inline tags must have become valid actions (no silent drops)
    if n_open and n_valid != n_open:
        reasons.append("malformed_action_present")

    # ── No OpenAI internal tool-calling vocabulary in the training text ─────
    # After normalize_record() expands legit multi_tool_use.parallel wrappers,
    # any REMAINING occurrence of these tokens is a prose leak inside
    # <think>/<reasoning> — our design never uses them, so the student must not
    # see them. (Run normalize_record first; otherwise legit wrappers trip this.)
    if "multi_tool_use" in full or "functions." in full:
        reasons.append("openai_vocab_leak")

    # ── GROUND: ref_id -> evidence_text bracket id ──────────────────────────
    ref_ids = set(_REF_ID.findall(full))
    if ref_ids:
        avail = set()
        for tc in (rec.get("tool_calls") or []):
            avail |= set(_BRACKET_ID.findall(tc.get("evidence_text", "") or ""))
        if not ref_ids.issubset(avail):
            reasons.append("dangling_ref_id")

    # de-dup while preserving order
    seen = set()
    reasons = [r for r in reasons if not (r in seen or seen.add(r))]
    return (not reasons), reasons


def passes_all(rec: dict, spec: dict) -> tuple[bool, list]:
    """Final keep decision = generator coarse filter AND design filter."""
    reasons = []
    if not rec.get("passes_quality_filter"):
        reasons.append("coarse:" + ",".join(rec.get("filter_reasons") or ["unknown"]))
    ok, dreasons = passes_design_filter(rec, spec)
    reasons.extend("design:" + r for r in dreasons)
    return (not reasons), reasons


# ── CLI: scan a jsonl and report a reject-reason histogram ───────────────────
def _main():
    import argparse
    from collections import Counter
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="trace jsonl (or glob dir)")
    ap.add_argument("--tool_yaml", default=str(DEFAULT_TOOL_YAML))
    ap.add_argument("--normalize", action="store_true",
                    help="apply normalize_record (expand multi_tool_use.parallel, "
                         "strip functions. prefix) before filtering")
    args = ap.parse_args()
    import glob
    files = sorted(glob.glob(args.input)) if "*" in args.input else (
        sorted(glob.glob(str(Path(args.input) / "*_traces.jsonl")))
        if Path(args.input).is_dir() else [args.input])
    spec = load_tool_spec(args.tool_yaml)
    print(f"valid actions ({len(spec)}): {sorted(spec)}")
    n = coarse_pass = design_pass = both_pass = 0
    design_reasons = Counter(); seen = set()
    for f in files:
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r.get("pair_id"), r.get("sample_idx"))
            if k in seen:
                continue
            seen.add(k); n += 1
            if args.normalize:
                normalize_record(r)
            c = bool(r.get("passes_quality_filter")); coarse_pass += c
            ok, dr = passes_design_filter(r, spec)
            design_pass += ok
            for x in dr:
                design_reasons[x] += 1
            both_pass += (c and ok)
    print(f"\nscanned unique traces: {n:,}")
    print(f"  coarse pass (passes_quality_filter): {coarse_pass:,} ({100*coarse_pass//max(n,1)}%)")
    print(f"  design pass                        : {design_pass:,} ({100*design_pass//max(n,1)}%)")
    print(f"  BOTH (final keep)                  : {both_pass:,} ({100*both_pass//max(n,1)}%)")
    print("\ndesign reject reasons (count of traces hitting each):")
    for reason, c in design_reasons.most_common():
        print(f"  {reason:<28} {c:6,}")


if __name__ == "__main__":
    _main()
