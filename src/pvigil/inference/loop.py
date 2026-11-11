"""The multi-turn agent loop, outside training.

This is the loop the policy was trained in, running against a served
checkpoint instead of a rollout worker. It is the same module both times, so
nothing the model sees here differs from what it saw in training.

One turn:

  1. the model receives the case, the task and the system prompt
  2. it writes <think>, then one <tool_call>, and stops
  3. the loop runs the query against PVAtlas and appends a role="tool"
     message whose content is JSON, {"results": [{ref_id, source, text}]}, so
     that the chat template wraps it as a tool response rather than the loop
     writing the wrapper by hand
  4. the model writes <reasoning> and <evidence>, and may query again
  5. this repeats until it writes <answer> or reaches the turn limit

The five blocks:

  <think>      planning, not checked against the records
  <tool_call>  {"name": ..., "arguments": {...}}, then stop
  <reasoning>  one claim, which the records must support
  <evidence>   <item ref_id="G1" source="guideline"/>, attached to the claim
               in the <reasoning> block immediately before it
  <answer>     the final answer

Every query is bounded by the rules of the episode: the region of the case
selects which guidelines are searched, and the date of the case bounds what
any query may return.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import openai

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── System prompt ──────────────

MIN_STEPS = 3
MAX_STEPS = 15
MAX_TOOL_CALLS = 10
# Upper limit on turns in an episode. The same budget as RL, where
# configs/rl/grpo.yaml sets max_assistant_turns to 16, so that the loop an
# episode runs in at inference is the loop it was trained in. A lower value
# cuts episodes short that training would have let continue.
MAX_TURNS = int(os.getenv("PVIGIL_MAX_TURNS", "16"))

# The system prompt. Identical to the one the rollout loop uses, because both
# read it from pvigil.agent.prompts. Compared with a single-turn prompt:
#   - No /no_think directive: Qwen3 native <think> mode is enabled
#   - No <analyze> tag: model plans inside <think> blocks
#   - Action space: <tool_call> / <reasoning> / <evidence> / <answer>
# The system prompt comes from the one place that defines it, md5-locked against
# the prompt the SFT data was built with. This module used to inline its own copy
# and fall back to it silently when the prompt file could not be read, which is
# exactly the drift the lock exists to prevent.
from ..agent.prompts import SYSTEM_PROMPT  # noqa: E402


# ── Tool definitions (hermes format, as in training) ───────────────────

# The nine query actions, read from the repository's own configs/tools.yaml.
#
# This module used to carry its own list of five tools and relied on a caller
# monkey-patching TOOL_SCHEMAS to the real nine after import. The names did not
# even match (retrieve_drug_label here against search_drug_label in the config),
# so running this file directly offered the model an action space the policy was
# never trained on. Reading the config removes the second copy.
from ..data.tool_schemas import load_tool_schemas  # noqa: E402

TOOL_SCHEMAS = load_tool_schemas()

# Valid tool names for routing
VALID_TOOLS = {
    # compatibility aliases for earlier tool names
    "retrieve_drug_label", "retrieve_guideline", "retrieve_kg",
    "retrieve_faers", "retrieve_meddra",
    # the nine query actions
    "search_pv_guideline", "search_clinical_guideline",
    "search_drug_label", "lookup_drug_pharmacology",
    "search_drug_adverse_effects", "search_drug_interactions",
    "search_drug_class_safety",
    "search_faers_signal", "lookup_meddra_code",
}


# ── Answer / tool call extraction ────────────────────────────────────────────
# Training rollout format uses:
#   <think>...</think>        (planning, like <analyze>)
#   <search name="tool_name">{JSON args}</search>   (tool call)
#   <reasoning>...</reasoning> + <cite>[G1]</cite>  (evidence-grounded claim)
#   <answer>...</answer>       (final answer)
#
# The hermes prompt format is also accepted (<analyze>, <tool_call>, <evidence>)
# to handle both old and new rollout styles.

_ANSWER_PAT = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# Training format: <search name="retrieve_drug_label">{"drug": "..."}</search>
_SEARCH_PAT = re.compile(
    r'<search(?:\s+name=["\']?([^"\'>\s]+)["\']?)?\s*>(.*?)</search>', re.DOTALL
)
# hermes format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
_TOOL_CALL_PAT = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
# Qwen3.5 native XML tool-call format:
#   <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>
# (the JSON _TOOL_CALL_PAT above does NOT match this — the body is XML, not {...})
_XML_FUNC_PAT = re.compile(r"<tool_call>\s*<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
# Fallback when </function>/</tool_call> are missing: grab name + rest of block.
_XML_FUNC_OPEN_PAT = re.compile(r"<tool_call>\s*<function=([^>\s]+)\s*>(.*)", re.DOTALL)
_XML_PARAM_PAT = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)


def extract_answer(text: str) -> str:
    m = _ANSWER_PAT.search(text)
    if m:
        answer_text = m.group(1).strip()
        lm = re.search(r"correct answer is\s*\[?([A-Fa-f])\]?", answer_text, re.IGNORECASE)
        if lm:
            return lm.group(1).upper()
        lm = re.search(r"\b([A-F])\b[^A-F]*$", answer_text)
        if lm:
            return lm.group(1).upper()
    m = re.search(r"correct answer is\s*\[?([A-Fa-f])\]?", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return ""


def extract_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """Extract tool call from model output.
    Supports TWO formats:
      1. Training format: <search name="retrieve_drug_label">{"drug": "warfarin"}</search>
      2. hermes format: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    """
    # Try training format first (more likely from RL-trained model)
    m = _SEARCH_PAT.search(text)
    if m:
        tool_name = (m.group(1) or "").strip()
        args_raw = (m.group(2) or "").strip()
        try:
            args = json.loads(args_raw) if args_raw else {}
        except (json.JSONDecodeError, TypeError):
            args = {"query": args_raw}  # Treat as raw query
        if tool_name in VALID_TOOLS:
            return {"name": tool_name, "arguments": args}
        # If no name attr, try to infer from args
        if not tool_name:
            if "drug" in args:
                tool_name = "retrieve_drug_label"
            elif "query" in args:
                tool_name = "retrieve_guideline"
            elif "entity" in args:
                tool_name = "retrieve_kg"
            elif "term" in args:
                tool_name = "retrieve_meddra"
            else:
                tool_name = "retrieve_kg"
            return {"name": tool_name, "arguments": args}

    # Try the hermes format
    m = _TOOL_CALL_PAT.search(text)
    if m:
        try:
            call = json.loads(m.group(1))
            # OpenAI parallel-tool-call wrapper. gpt-4.1-mini, even under
            # tool_choice="none", writes multi-tool calls in its text content as:
            #   {"tool_uses":[{"recipient_name":"functions.search_drug_label","parameters":{...}}, ...]}
            #   {"name":"multi_tool_use.parallel","parameters":{"tool_uses":[...]}}
            # Our agent loop executes ONE tool per turn, so take the FIRST tool_use;
            # the model re-requests the rest on subsequent turns if it still needs
            # them. Without this, call.get("name") is "" / "multi_tool_use.parallel",
            # neither is in VALID_TOOLS, so the tool never runs → EMPTY evidence.
            tool_uses = None
            if isinstance(call.get("tool_uses"), list) and call["tool_uses"]:
                tool_uses = call["tool_uses"]
            elif (
                isinstance(call.get("parameters"), dict)
                and isinstance(call["parameters"].get("tool_uses"), list)
                and call["parameters"]["tool_uses"]
            ):
                tool_uses = call["parameters"]["tool_uses"]
            if tool_uses:
                first = tool_uses[0]
                name = (
                    first.get("recipient_name") or first.get("name") or ""
                ).split(".")[-1].strip()  # strip "functions." prefix
                args = first.get("parameters", first.get("arguments", {}))
                if isinstance(args, str):
                    args = json.loads(args)
                if name in VALID_TOOLS:
                    return {"name": name, "arguments": args}
            name = call.get("name", "")
            args = call.get("arguments", call.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            if name in VALID_TOOLS:
                return {"name": name, "arguments": args}
        except (json.JSONDecodeError, TypeError):
            pass

    # Try Qwen3.5 native XML format:
    #   <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>
    m = _XML_FUNC_PAT.search(text) or _XML_FUNC_OPEN_PAT.search(text)
    if m:
        name = (m.group(1) or "").strip()
        body = m.group(2) or ""
        if name in VALID_TOOLS:
            args = {
                k.strip(): v.strip()
                for k, v in _XML_PARAM_PAT.findall(body)
            }
            return {"name": name, "arguments": args}

    # Fallback: gpt-4.1-mini sometimes emits the parallel wrapper WITHOUT a
    # <tool_call> tag, e.g.  <multi_tool_use.parallel> {"tool_uses":[...]} ...
    # so neither _TOOL_CALL_PAT nor the XML pattern above matches. Grab the first
    # "tool_uses" array directly from the raw text and take its first tool.
    if '"tool_uses"' in text or "'tool_uses'" in text:
        tool_uses = _extract_tool_uses_array(text)
        if tool_uses:
            first = tool_uses[0]
            name = (
                first.get("recipient_name") or first.get("name") or ""
            ).split(".")[-1].strip()
            args = first.get("parameters", first.get("arguments", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {}
            if name in VALID_TOOLS:
                return {"name": name, "arguments": args}

    return None


def _extract_tool_uses_array(text: str):
    """Extract the first JSON `tool_uses` array from raw text via bracket
    matching (tolerates surrounding <multi_tool_use.parallel> tags / prose).
    Returns the parsed list, or None."""
    key = text.find('"tool_uses"')
    if key < 0:
        key = text.find("'tool_uses'")
    if key < 0:
        return None
    lb = text.find("[", key)
    if lb < 0:
        return None
    depth = 0
    for i in range(lb, len(text)):
        ch = text[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[lb:i + 1])
                except (json.JSONDecodeError, TypeError):
                    return None
    return None


def truncate_at_tool_call(text: str) -> str:
    """Truncate text at end of first </search> or </tool_call> tag."""
    # Try </search> first (training format)
    idx = text.find("</search>")
    if idx >= 0:
        return text[:idx + len("</search>")]
    # Then </tool_call>
    idx = text.find("</tool_call>")
    if idx >= 0:
        return text[:idx + len("</tool_call>")]
    # gpt-4.1-mini parallel wrapper closing tag
    idx = text.find("</multi_tool_use.parallel>")
    if idx >= 0:
        return text[:idx + len("</multi_tool_use.parallel>")]
    return text


# ── Prompt helpers ───────────────────────────────────────────────────────────

def format_options(options) -> str:
    letters = "ABCDEFGH"
    if isinstance(options, dict):
        return "\n".join(f"  {k}. {v}" for k, v in sorted(options.items()))
    return "\n".join(f"  {letters[i]}. {o}" for i, o in enumerate(options))


def _format_tools_section(tool_schemas: List[dict]) -> str:
    """Replicate Qwen3 chat template's `# Tools` injection format, so we can
    bake it into the system prompt as plain text. This guarantees ALL models
    (including those whose chat template doesn't process `tools=` arg, e.g.
    MedGemma / Gemma-4) see the IDENTICAL tool-aware prompt — fair head-to-head.
    """
    tools_json = "\n".join(json.dumps(t, ensure_ascii=False) for t in tool_schemas)
    return (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{tools_json}\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>"
    )


# When BAKE_TOOLS=1, append tool schemas to system prompt as text and skip the
# tools= API arg (avoids double-injection on tool-aware templates). Required
# for baseline inference across multiple models with different chat templates.
# Read once from the repository tool config, so the action space here is the
# action space the config declares and nothing can patch it to a different one.
BAKE_TOOLS = os.environ.get("BAKE_TOOLS", "0") == "1"
_SYSTEM_PROMPT_CACHE = None


def _get_effective_system_prompt() -> str:
    global _SYSTEM_PROMPT_CACHE
    if _SYSTEM_PROMPT_CACHE is not None:
        return _SYSTEM_PROMPT_CACHE
    if BAKE_TOOLS:
        _SYSTEM_PROMPT_CACHE = SYSTEM_PROMPT + "\n\n" + _format_tools_section(TOOL_SCHEMAS)
        logger.info(
            f"[BAKE_TOOLS=1] tools baked into system prompt: "
            f"{len(TOOL_SCHEMAS)} tool defs, total len={len(_SYSTEM_PROMPT_CACHE)}"
        )
    else:
        _SYSTEM_PROMPT_CACHE = SYSTEM_PROMPT
    return _SYSTEM_PROMPT_CACHE


def build_initial_messages(q: dict) -> List[dict]:
    stem = q.get("question_stem", q.get("question", ""))
    opts = format_options(q.get("options", []))
    user = f"{stem}\n\nOptions:\n{opts}"
    # One system prompt, the same one the policy was trained on, with nothing
    # added per task: the activity label of a task is never put in front of the
    # model, so what is measured is the model and not the label.
    sys_content = _get_effective_system_prompt()
    return [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": user},
    ]


# ── Evidence retrieval (routes to PVAtlas server) ────────────────────────────

_CASE_DATE_LINE = re.compile(
    r"(?:case|report|receipt|received|reported)\s*(?:date)?\s*[:\-]\s*"
    r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{8})", re.IGNORECASE)


def _infer_case_date(question: str) -> str:
    """The date of the case, which bounds every query of this episode.

    Returns "" when the case states no date, and the episode then runs without
    the date rule. Callers that know the date should pass it explicitly rather
    than rely on this.
    """
    m = _CASE_DATE_LINE.search(question or "")
    return m.group(1) if m else ""


def _infer_region(question: str) -> str:
    q = question.lower()
    us_kw = {"fda", "united states", "u.s.", "faers"}
    eu_kw = {"ema", "europe", "european", "eudravigilance"}
    if any(k in q for k in us_kw):
        return "US"
    if any(k in q for k in eu_kw):
        return "EU"
    return "GLOBAL"


def _rxnorm_normalize(drug_name: str, timeout: int = 10) -> Optional[str]:
    """Normalize drug name to INN via RxNorm (e.g. Frusemide → furosemide).
    Returns normalized name or None on failure."""
    import urllib.parse
    import urllib.request
    enc = urllib.parse.quote(drug_name)
    try:
        # Step 1: approximate match → rxcui
        url = f"https://rxnav.nlm.nih.gov/REST/approximateTerm.json?term={enc}&maxEntries=1"
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read())
            candidates = data.get("approximateGroup", {}).get("candidate", [])
            if not candidates:
                return None
            rxcui = candidates[0].get("rxcui", "")
            if not rxcui:
                return None
        # Step 2: rxcui → properties → canonical name
        url2 = f"https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/properties.json"
        with urllib.request.urlopen(url2, timeout=timeout) as resp:
            data = json.loads(resp.read())
            inn = data.get("properties", {}).get("name", "")
            if inn and inn.lower() != drug_name.lower():
                logger.info(f"RxNorm normalized: {drug_name} → {inn}")
                return inn
    except Exception:
        pass
    return None


# Cache for INN normalization (avoid repeated API calls for same drug)
_inn_cache: Dict[str, Optional[str]] = {}


async def _fetch_drug_label_direct(drug_name: str, section: str = "adverse_reactions") -> str:
    """Directly call DailyMed API for drug label — bypasses PVAtlas server.
    Includes INN normalization via RxNorm (e.g. Frusemide → furosemide).
    """
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET

    sections = [section] if section and section != "all" else [
        "adverse_reactions", "drug_interactions", "warnings_and_precautions",
        "contraindications",
    ]

    LOINC = {
        "adverse_reactions": "34084-4", "drug_interactions": "34073-7",
        "warnings_and_precautions": "43685-7", "warnings": "34071-1",
        "contraindications": "34070-3", "pregnancy": "42228-7",
        "indications_and_usage": "34067-9", "boxed_warning": "34066-1",
    }
    LOINC_REV = {v: k for k, v in LOINC.items()}

    def _clean(elem):
        texts = []
        if elem.text: texts.append(elem.text.strip())
        for child in elem:
            texts.append(_clean(child))
            if child.tail: texts.append(child.tail.strip())
        return " ".join(t for t in texts if t)

    loop = asyncio.get_event_loop()

    # Step 0: INN normalization via RxNorm (Frusemide → furosemide, etc.)
    cache_key = drug_name.strip().lower()
    if cache_key not in _inn_cache:
        _inn_cache[cache_key] = await loop.run_in_executor(
            None, lambda: _rxnorm_normalize(drug_name)
        )
    inn_name = _inn_cache[cache_key]

    # Try normalized name first, then original, then stripped salt suffixes
    search_names = []
    if inn_name:
        search_names.append(inn_name)
    search_names.append(drug_name)
    # Strip common salt suffixes: "montelukast sodium" → "montelukast"
    stripped = re.sub(
        r"\s+(sodium|potassium|calcium|hydrochloride|bromide|sulphate|sulfate|"
        r"maleate|fumarate|tartrate|mesylate|besylate|acetate|phosphate|"
        r"succinate|citrate|dihydrate|monohydrate|hcl)\b",
        "", drug_name, flags=re.IGNORECASE,
    ).strip()
    if stripped.lower() != drug_name.lower() and stripped not in search_names:
        search_names.append(stripped)

    # Step 1: search DailyMed for setid (try each name variant)
    def _search():
        for name in search_names:
            enc = urllib.parse.quote(name, safe="")
            url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?drug_name={enc}&pagesize=1"
            try:
                req = urllib.request.Request(url, headers={"Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read())
                    results = data.get("data", [])
                    if results:
                        logger.info(f"DailyMed found '{name}' (searched as variant of '{drug_name}')")
                        return results[0].get("setid")
            except Exception:
                continue
        return None

    setid = await loop.run_in_executor(None, _search)
    if not setid:
        # Fallback to openFDA — also try name variants
        def _openfda():
            for name in search_names:
                for field in ("openfda.generic_name", "openfda.brand_name"):
                    query = f'{field}:"{urllib.parse.quote(name)}"'
                url = f"https://api.fda.gov/drug/label.json?search={query}&limit=1"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "PVigil/0.1"})
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        data = json.loads(resp.read())
                        results = data.get("results", [])
                        if results:
                            label = results[0]
                            parts = [f"DRUG LABEL: {drug_name.upper()} (openFDA)"]
                            for sec in sections:
                                val = label.get(sec)
                                if val:
                                    text = " ".join(val) if isinstance(val, list) else str(val)
                                    text = re.sub(r"<[^>]+>", " ", text)
                                    text = re.sub(r"\s+", " ", text).strip()[:1500]
                                    parts.append(f"\n[{sec.upper().replace('_',' ')}]\n{text}")
                            return "\n".join(parts) if len(parts) > 1 else None
                except Exception:
                    continue
            return None

        result = await loop.run_in_executor(None, _openfda)
        if result:
            return result
        return f"(No drug label found for '{drug_name}' in DailyMed or openFDA.)"

    # Step 2: fetch SPL XML and parse sections
    def _fetch_and_parse():
        url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=20) as resp:
                xml_text = resp.read().decode("utf-8", errors="replace")
        except Exception:
            return None

        ns_match = re.search(r'xmlns="([^"]+)"', xml_text)
        ns_prefix = "{" + ns_match.group(1) + "}" if ns_match else ""

        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return None

        requested_codes = {LOINC[s] for s in sections if s in LOINC}
        if not requested_codes:
            requested_codes = set(LOINC.values())

        found = {}
        for component in root.iter(f"{ns_prefix}component"):
            for sec_elem in component.iter(f"{ns_prefix}section"):
                code_elem = sec_elem.find(f"{ns_prefix}code")
                if code_elem is None:
                    continue
                loinc = code_elem.get("code", "")
                if loinc not in requested_codes:
                    continue
                sec_name = LOINC_REV.get(loinc, loinc)
                if sec_name in found:
                    continue
                text = _clean(sec_elem)[:2000]
                found[sec_name] = text

        if not found:
            return None

        parts = [f"DRUG LABEL: {drug_name.upper()} (DailyMed, setid={setid})"]
        for sec_name, text in found.items():
            header = sec_name.replace("_", " ").upper()
            parts.append(f"\n[{header}]\n{text}")
        return "\n".join(parts)

    result = await loop.run_in_executor(None, _fetch_and_parse)
    if result:
        return result
    return f"(Drug label found for '{drug_name}' but failed to parse sections.)"


# ── Guideline query enhancement ──────────────────────────────────────────────
# Maps vague model queries to more specific retrieval terms that better match
# the actual guideline section titles/content in PVAtlas.

_GUIDELINE_ENHANCEMENTS = [
    # Causality assessment
    (r"causality|causal.*relationship|WHO.?UMC",
     " WHO-UMC causality categories certain probable possible unlikely unassessable "
     "temporal relationship dechallenge rechallenge alternative explanation"),
    # Naranjo
    (r"naranjo",
     " Naranjo adverse drug reaction probability scale score "
     "definite probable possible doubtful"),
    # RUCAM / DILI
    (r"rucam|dili|drug.?induced liver|hepatotoxicity",
     " RUCAM Roussel Uclaf causality assessment method liver injury "
     "hepatocellular cholestatic ALT bilirubin Hy's Law score"),
    # Expectedness / listedness
    (r"expected|unexpected|listedness|listed.*label",
     " expectedness assessment listed unlisted reference safety information RSI "
     "SmPC summary of product characteristics company core data sheet CCDS "
     "ICH E2A E2D unexpected adverse reaction"),
    # ICSR validity / minimum criteria
    (r"ICSR|minimum criteria|valid.*report|case validity",
     " minimum criteria valid ICSR identifiable patient reporter suspect drug "
     "adverse reaction ICH E2B E2D four elements case validity"),
    # Signal detection
    (r"signal.*detect|disproportionality|PRR|ROR",
     " signal detection disproportionality analysis PRR proportional reporting ratio "
     "ROR reporting odds ratio EBGM information component IC"),
    # Seriousness
    (r"serious|seriousness",
     " seriousness criteria death life-threatening hospitalization disability "
     "congenital anomaly medically important ICH E2A E2D"),
    # Expedited reporting
    (r"expedited|reporting.*timeline|15.?day|clock start",
     " expedited reporting 15-day calendar day clock start date "
     "serious unexpected adverse reaction ICH E2A E2D"),
    # MedDRA coding
    (r"meddra|coding|preferred term|SOC|system organ class",
     " MedDRA coding preferred term PT high level term HLT "
     "high level group term HLGT system organ class SOC lowest level term LLT"),
    # Medical procedure vs adverse reaction
    (r"procedure|surgical|medical procedure",
     " surgical and medical procedures SOC not adverse reaction "
     "procedure complication intervention ICH E2B coding convention"),
]

def _enhance_guideline_query(query: str) -> str:
    """Add task-specific keywords to improve guideline retrieval precision."""
    q_lower = query.lower()
    for pattern, expansion in _GUIDELINE_ENHANCEMENTS:
        if re.search(pattern, q_lower, re.IGNORECASE):
            return query + expansion
    return query


# ── Tool-call disk cache ─────────────────────────────────────────────────────
# Keyed by (tool_name, canonical args). Shared across all questions within an
# eval run and persisted to a jsonl file so reruns can resume. Tool outputs are
# deterministic w.r.t. (tool, args), so sharing is safe.

import hashlib
import threading

_TOOL_CACHE: Dict[str, str] = {}
_TOOL_CACHE_FILE: Optional[Path] = None
_TOOL_CACHE_LOCK = threading.Lock()
_TOOL_CACHE_HITS = 0
_TOOL_CACHE_MISSES = 0


def _tool_cache_key(tool_name: str, args: Dict[str, Any], as_of: str = "") -> str:
    # Canonicalize: lowercase string values, sort keys, drop empty / None.
    norm = {}
    for k, v in (args or {}).items():
        if v is None or v == "":
            continue
        if isinstance(v, str):
            norm[k] = v.strip().lower()
        else:
            norm[k] = v
    # The date rule belongs in the key. Without it an episode whose case is
    # older would be served a result retrieved for a later one, and the gate
    # would be undone by a cache hit.
    raw = json.dumps({"tool": tool_name, "args": norm, "as_of": as_of},
                     sort_keys=True,
                     ensure_ascii=False)
    return hashlib.sha1(raw.encode()).hexdigest()


def _tool_cache_load(cache_path: Path) -> None:
    global _TOOL_CACHE_FILE
    _TOOL_CACHE_FILE = cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        # errors="ignore": a partial/interleaved write from concurrent shards can
        # leave invalid UTF-8 bytes; tolerate them instead of crashing the whole run.
        with open(cache_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    _TOOL_CACHE[row["key"]] = row["value"]
                except Exception:
                    continue
    logger.info(f"[tool_cache] loaded {len(_TOOL_CACHE)} entries from {cache_path}")


def _tool_cache_get(key: str) -> Optional[str]:
    global _TOOL_CACHE_HITS
    v = _TOOL_CACHE.get(key)
    if v is not None:
        _TOOL_CACHE_HITS += 1
    return v


def _tool_cache_set(key: str, value: str) -> None:
    global _TOOL_CACHE_MISSES
    _TOOL_CACHE_MISSES += 1
    with _TOOL_CACHE_LOCK:
        if key in _TOOL_CACHE:
            return
        _TOOL_CACHE[key] = value
        if _TOOL_CACHE_FILE is not None:
            try:
                with open(_TOOL_CACHE_FILE, "a") as f:
                    f.write(json.dumps({"key": key, "value": value},
                                       ensure_ascii=False) + "\n")
            except Exception as e:
                logger.warning(f"[tool_cache] write failed: {e}")


async def execute_tool_call(
    http_client: httpx.AsyncClient,
    retriever_url: str,
    tool_name: str,
    tool_args: dict,
    question: str,
    search_id: int,
    case_date: str = "",
) -> str:
    """Execute a tool call by routing to the appropriate backend.

    Results are cached on disk keyed by (tool_name, canonical args) — reruns
    and repeat calls for the same drug/term return instantly.
    """

    case_date = case_date or _infer_case_date(question)
    if case_date:
        tool_args = dict(tool_args, as_of_date=case_date)
    cache_key = _tool_cache_key(tool_name, tool_args, case_date)
    cached = _tool_cache_get(cache_key)
    if cached is not None:
        return f"--- Search #{search_id} results ({tool_name}) [cached] ---\n{cached}"

    result = await _execute_tool_call_impl(
        http_client, retriever_url, tool_name, tool_args, question, search_id,
    )
    # Cache the raw evidence body (strip the search header so cached replays
    # can re-wrap with their own search_id).
    header_end = result.find("\n")
    body = result[header_end + 1:] if header_end >= 0 else result
    if body and not body.startswith("(Error:") and not body.startswith("(Tool "):
        _tool_cache_set(cache_key, body)
    return result


# Every tool call goes through the dispatcher the training environment uses,
# so an identifier the model sees here is the identifier it saw in training.
# One code path, no drift between the two.

_RETRIEVE_ALL_SYNC = None
_RETRIEVE_SYNC_CLIENT = None  # singleton sync httpx.Client per process


def _ensure_retrieve_sync(retriever_url: str):
    """Lazy-import training dispatcher + create singleton sync httpx.Client."""
    global _RETRIEVE_ALL_SYNC, _RETRIEVE_SYNC_CLIENT
    if _RETRIEVE_ALL_SYNC is None:
        # The same dispatcher the RL environment uses, so an identifier the model
        # sees here is the identifier it saw in training: stable and derived from
        # the source metadata, never a per-call counter that collides across turns.
        from ..tools.query_actions import _retrieve_all_sync as _ras
        _RETRIEVE_ALL_SYNC = _ras
    if _RETRIEVE_SYNC_CLIENT is None:
        import httpx as _httpx
        _RETRIEVE_SYNC_CLIENT = _httpx.Client(base_url=retriever_url, timeout=600.0)
    return _RETRIEVE_ALL_SYNC, _RETRIEVE_SYNC_CLIENT


# Structural edges the retriever adds as graph metadata (node->section, drug<->
# label) — NOT real KG knowledge; excluded from [K-edge] (mirrors the rollout loop).
_KG_STRUCTURAL_REL = {"has_section", "has_label_section", "same_drug",
                      "contains_guideline", "has_guideline"}


def _format_kg_edges(result: dict) -> str:
    """Render real KG relation edges as [K-edge] lines, byte-for-byte matching
    the rollout loop's evidence formatter (structural filter, dedup, human-readable
    names, cap 15). The retriever returns edges in result['evidence_graph'] but
    neither display_text nor the items fallback renders them, so without this the
    SFT teacher never sees/cites KG relations — the whole point of the regen."""
    eg = (result.get("evidence_graph") or {}) if isinstance(result, dict) else {}
    seen = set()
    lines = []
    for e in eg.get("edges", []):
        rel = e.get("relation", "")
        if not rel or rel.strip().lower() in _KG_STRUCTURAL_REL:
            continue
        src = e.get("source_name") or e.get("source", "")
        tgt = e.get("target_name") or e.get("target", "")
        if not (src and tgt):
            continue
        key = (src, rel, tgt)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"[K-edge] (kg) | {src} --[{rel}]--> {tgt}")
        if len(seen) >= 15:
            break
    return "\n".join(lines)


async def _execute_tool_call_impl(
    http_client: httpx.AsyncClient,
    retriever_url: str,
    tool_name: str,
    tool_args: dict,
    question: str,
    search_id: int,
) -> str:
    """Thin wrapper around training's _retrieve_all_sync dispatcher."""

    region = tool_args.get("region", _infer_region(question))
    # The date rule of the episode. Set by the caller, never by the model.
    as_of = tool_args.pop("as_of_date", "") or _infer_case_date(question)
    retrieve_all_sync, sync_client = _ensure_retrieve_sync(retriever_url)
    # Build terms from tool-specific args (model doesn't pass "terms" directly)
    terms_arg = []
    if tool_args.get("drug"):
        terms_arg.append(tool_args["drug"])
    if tool_args.get("concomitant_drug"):
        terms_arg.append(tool_args["concomitant_drug"])
    if tool_args.get("term"):
        terms_arg.append(tool_args["term"])

    def _do():
        # run_in_executor does not carry the context into the worker thread,
        # so the date rule is set inside it.
        from ..tools.query_actions import set_as_of_date, reset_as_of_date
        token = set_as_of_date(as_of)
        try:
            return retrieve_all_sync(
                sync_client, retriever_url, question, terms_arg, tool_name,
                tool_args, region,
                8,    # top_k_guideline, as in the training tool config
                120,  # max_subgraph_nodes, as in the training tool config
            )
        finally:
            reset_as_of_date(token)

    try:
        result = await asyncio.get_event_loop().run_in_executor(None, _do)
    except Exception as e:
        logger.warning(
            f"Tool {tool_name} dispatch failed: {type(e).__name__}: {e!r}"
        )
        return f"(Tool {tool_name} failed: {type(e).__name__}: {e!r})"

    display = result.get("display_text") if isinstance(result, dict) else None
    if not display and isinstance(result, dict):
        items = result.get("items", [])
        if items:
            parts = []
            for it in items:
                rid = it.get("ref_id", "")
                src = it.get("source", "")
                txt = (it.get("text") or "")[:600]
                parts.append(f"[{rid}] ({src}) {txt}")
            display = "\n".join(parts)
    if not display:
        display = "(No evidence retrieved.)"
    # Append KG relation edges as [K-edge] lines (RL/deploy parity). The retriever
    # returns them in evidence_graph but display_text/items never include them.
    edge_lines = _format_kg_edges(result) if isinstance(result, dict) else ""
    if edge_lines:
        display = f"{display}\n{edge_lines}"
    return f"--- Search #{search_id} results ({tool_name}) ---\n{display}"


# ── Single-question agent loop ──────────────────────────────

async def run_episode(
    llm_client: openai.AsyncOpenAI,
    hf_id: str,
    http_client: httpx.AsyncClient,
    retriever_url: str,
    q: dict,
    idx: int,
    sem: asyncio.Semaphore,
    args,
) -> dict:
    qid = q.get("pair_id", str(idx))
    question_stem = q.get("question_stem", q.get("question", ""))
    correct_answer = (q.get("correct_answer") or "").strip().upper()
    # The rule of this episode: every query below returns only records dated
    # before this. An explicit field on the task wins; otherwise the date is
    # read out of the case text, and when the case states none the episode
    # runs without the rule.
    _case_date = str(q.get("case_date") or q.get("received_date") or "") \
        or _infer_case_date(question_stem)

    rc = q.get("reasoning_complexity", "unknown")
    if isinstance(rc, dict):
        rc = rc.get("judgment_complexity", "unknown")

    messages = build_initial_messages(q)
    all_text = ""  # Accumulate all model outputs
    search_count = 0
    turn = 0
    tool_calls_log = []
    predicted = ""

    async with sem:
        while turn < MAX_TURNS:
            turn += 1

            # ── Generate ──
            try:
                # Pass tools= so vLLM injects the tool schemas (hermes <tools>...</tools>)
                # into the system prompt, which is what the model was trained against
                # and is required for it to emit proper <tool_call>{json}</tool_call>
                # blocks. Without it the model degrades to using <tool_call> as a
                # generic structural tag.
                # When BAKE_TOOLS=1: tool schemas already in system prompt text, so
                # skip tools= arg to avoid Qwen3's template re-injecting them (duplicate).
                # When BAKE_TOOLS=0 (default, legacy): pass tools= and let chat template
                # handle injection — works for Qwen3 only.
                if os.getenv("PVIGIL_LLM_AZURE") == "1":
                    # gpt-5.x: deployment as model, max_completion_tokens (not max_tokens), default temp.
                    _api_kwargs = dict(
                        model=os.getenv("PVIGIL_AZURE_DEPLOYMENT", "gpt-5.4"), messages=messages,
                        max_completion_tokens=args.max_new_tokens,
                    )
                else:
                    _api_kwargs = dict(
                        model=hf_id, messages=messages,
                        temperature=getattr(args, "temperature", 0.6),
                        top_p=getattr(args, "top_p", 0.95),
                        max_tokens=args.max_new_tokens,
                    )
                if not BAKE_TOOLS:
                    _api_kwargs["tools"] = TOOL_SCHEMAS
                    _api_kwargs["tool_choice"] = "none"
                resp = await llm_client.chat.completions.create(**_api_kwargs)
                gen_text = resp.choices[0].message.content or ""
            except Exception as e:
                logger.warning(f"Generation failed for {qid} turn {turn}: {e}")
                break

            # ── Check for tool call ──
            tool_call = extract_tool_call(gen_text)

            if tool_call and search_count < MAX_TOOL_CALLS:
                # Truncate at </tool_call>
                gen_text = truncate_at_tool_call(gen_text)
                all_text += gen_text + "\n"
                messages.append({"role": "assistant", "content": gen_text})

                # Execute tool
                search_count += 1
                tool_name = tool_call["name"]
                tool_args = tool_call["arguments"]
                evidence_text = await execute_tool_call(
                    http_client, retriever_url,
                    tool_name, tool_args,
                    question_stem, search_count,
                    case_date=_case_date,
                )

                # Retain full retrieved evidence text per tool call — required for
                # downstream citation-grounding eval (Cat 1/2/3 metrics). Kept as the
                # raw retriever text; the model-visible message below uses native JSON.
                tool_calls_log.append({
                    "search_id": search_count,
                    "tool": tool_name,
                    "args": tool_args,
                    "evidence_text": evidence_text,
                })

                # Qwen-native tool result: role="tool" with the retriever output as JSON
                # {"results":[{ref_id,source,organization,text}]}. The chat template wraps
                # it in <tool_response>. NO per-tool instruction is injected — guidance
                # lives in the system prompt (matches verl-native tool handling + the SFT
                # format). Parsed from evidence_text; organization is not exposed in this
                # standalone eval's rendered text, so it is left empty (same structural
                # shape; reward org-integrity falls back to source-type match).
                # Every item here comes from a query the model itself issued.
                # Nothing is prepended on its behalf.
                _tool_items = []
                for _m in re.finditer(
                    r"\[(?P<rid>[^\]]+)\]\s*\((?P<src>[^)]+)\)[ \t]*(?P<body>.*?)(?=\n\[[^\]]+\]\s*\(|\n===|\Z)",
                    evidence_text, re.DOTALL):
                    _tool_items.append({"ref_id": _m.group("rid").strip(),
                                        "source": _m.group("src").strip(),
                                        "organization": "", "url": "", "title": "",
                                        "text": _m.group("body").strip()})
                messages.append({"role": "tool",
                                 "content": json.dumps({"results": _tool_items}, ensure_ascii=False)})
                continue

            # ── No tool call: check for answer ──
            all_text += gen_text + "\n"

            answer = extract_answer(gen_text)
            if answer:
                predicted = answer
                break

            # ── No tool call and no answer: check if we should nudge ──
            # If model didn't emit tool_call or answer, nudge it
            messages.append({"role": "assistant", "content": gen_text})
            messages.append({
                "role": "user",
                "content": (
                    "Continue your analysis. You may call a tool for more evidence, "
                    "add more <reasoning>/<evidence> pairs, or provide your <answer>."
                ),
            })

    # Final fallback: try to extract answer from accumulated text
    if not predicted:
        predicted = extract_answer(all_text)

    is_correct = predicted == correct_answer and predicted != ""

    return {
        "pair_id": qid,
        "model": args.model_key,
        "question": question_stem,
        "correct_answer": correct_answer,
        "predicted": predicted,
        "is_correct": is_correct,
        "full_trace": all_text,
        "tool_calls": tool_calls_log,
        "num_tool_calls": search_count,
        "num_turns": turn,
        "task_id": q.get("task_id", ""),
        "task_name": q.get("task_name", ""),
        "difficulty_level": q.get("difficulty_level", "unknown"),
        "reasoning_complexity": rc,
        "question_format": q.get("question_format", ""),
    }


# ── Statistics ───────────────────────────────────────────────────────────────

def compute_statistics(results: list, model_key: str) -> dict:
    total = len(results)
    correct = sum(1 for r in results if r.get("is_correct", False))
    acc = correct / total if total else 0

    def acc_dict(store):
        return {k: {"accuracy": round(v["correct"] / v["total"], 4),
                     "correct": v["correct"], "total": v["total"]}
                for k, v in sorted(store.items(), key=lambda x: -x[1]["total"])}

    by_task, by_diff, by_complexity, by_format = {}, {}, {}, {}
    for r in results:
        rc = r.get("reasoning_complexity", "unknown")
        for key, store in [
            (r.get("task_id") or "unknown", by_task),
            (r.get("difficulty_level", "unknown"), by_diff),
            (rc, by_complexity),
            (r.get("question_format", "unknown"), by_format),
        ]:
            store.setdefault(key, {"correct": 0, "total": 0})
            store[key]["total"] += 1
            if r.get("is_correct"):
                store[key]["correct"] += 1

    # Tool usage stats
    avg_tools = sum(r.get("num_tool_calls", 0) for r in results) / total if total else 0
    avg_turns = sum(r.get("num_turns", 0) for r in results) / total if total else 0
    tool_dist = {}
    for r in results:
        for tc in r.get("tool_calls", []):
            name = tc.get("tool", "unknown")
            tool_dist[name] = tool_dist.get(name, 0) + 1

    return {
        "model": model_key,
        "total": total,
        "correct": correct,
        "accuracy": round(acc, 4),
        "avg_tool_calls": round(avg_tools, 2),
        "avg_turns": round(avg_turns, 2),
        "tool_usage": tool_dist,
        "by_task": acc_dict(by_task),
        "by_difficulty": acc_dict(by_diff),
        "by_reasoning_complexity": acc_dict(by_complexity),
        "by_question_format": acc_dict(by_format),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

async def run(args):
    questions = [json.loads(l) for l in open(args.questions) if l.strip()]
    if args.max_samples > 0:
        questions = questions[:args.max_samples]
    logger.info(f"Questions: {len(questions)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / f"{args.model_key}_results.jsonl"
    stats_file = output_dir / f"{args.model_key}_statistics.json"

    # Tool cache: shared across all questions and reruns in this output dir.
    _tool_cache_load(output_dir / "tool_cache.jsonl")

    # Resume support
    done_ids: set = set()
    existing: list = []
    if results_file.exists():
        with open(results_file) as f:
            for line in f:
                r = json.loads(line)
                done_ids.add(str(r.get("pair_id", "")))
                existing.append(r)
    logger.info(f"Already done: {len(done_ids)} — resuming")

    pending = [(i, q) for i, q in enumerate(questions)
               if str(q.get("pair_id", i)) not in done_ids]
    logger.info(f"Pending: {len(pending)}")

    if os.getenv("PVIGIL_LLM_AZURE") == "1":
        # Teacher mode: gpt-5.x via Azure (deployment-based). env-gated so normal vLLM eval unaffected.
        llm_client = openai.AsyncAzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            timeout=300,
        )
    else:
        llm_client = openai.AsyncOpenAI(
            base_url=args.api_base,
            api_key="EMPTY",
            timeout=300,
        )
    sem = asyncio.Semaphore(args.concurrency)
    counter = {"done": 0, "correct": 0}
    total_existing_correct = sum(1 for r in existing if r.get("is_correct", False))

    out_f = open(results_file, "a")

    async with httpx.AsyncClient() as http_client:
        async def handle(idx: int, q: dict):
            record = await run_episode(
                llm_client, args.hf_id, http_client,
                args.retriever_url, q, idx, sem, args,
            )
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            counter["done"] += 1
            if record["is_correct"]:
                counter["correct"] += 1
            if counter["done"] % 50 == 0 or counter["done"] == len(pending):
                done_total = len(existing) + counter["done"]
                correct_total = total_existing_correct + counter["correct"]
                acc = correct_total / done_total if done_total else 0
                avg_tc = sum(r.get("num_tool_calls", 0) for r in existing) + \
                         sum(1 for _ in range(counter["done"]))  # approx
                logger.info(
                    f"  [{done_total}/{len(questions)}]  acc={acc:.1%}"
                    f"  ({correct_total}/{done_total})"
                    f"  avg_turns={record.get('num_turns', 0)}"
                )

        tasks = [asyncio.create_task(handle(i, q)) for i, q in pending]
        await asyncio.gather(*tasks)

    out_f.close()

    all_results = [json.loads(l) for l in open(results_file)]
    stats = compute_statistics(all_results, args.model_key)
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"  Model       : {args.model_key}")
    print(f"  Accuracy    : {stats['accuracy']:.2%}  ({stats['correct']}/{stats['total']})")
    print(f"  Avg tools   : {stats['avg_tool_calls']}")
    print(f"  Avg turns   : {stats['avg_turns']}")
    print(f"  Tool usage  : {stats['tool_usage']}")
    total_tool = _TOOL_CACHE_HITS + _TOOL_CACHE_MISSES
    hit_rate = _TOOL_CACHE_HITS / total_tool if total_tool else 0
    print(f"  Tool cache  : {_TOOL_CACHE_HITS} hits / {_TOOL_CACHE_MISSES} misses  "
          f"({hit_rate:.1%} hit, {len(_TOOL_CACHE)} entries)")
    print(f"{'='*60}")
    print("\nBy task:")
    for t, v in stats["by_task"].items():
        print(f"  {t:45s}  {v['correct']:4d}/{v['total']:4d} = {v['accuracy']:.1%}")


def main():
    parser = argparse.ArgumentParser(description="multi-turn agent evaluation")
    parser.add_argument("--hf_id", required=True,
                        help="Model path or ID as registered in vLLM server")
    parser.add_argument("--model_key", required=True)
    parser.add_argument("--api_base", default=os.environ.get("PVIGIL_API_BASE", "http://localhost:30000/v1"))
    parser.add_argument("--retriever_url", default="http://localhost:8010")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--output_dir", default="evaluation_results")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=16,
                        help="Lower than a single-turn default since multi-turn uses more API calls")
    parser.add_argument("--max_new_tokens", type=int, default=2048,
                        help="Per-turn token limit (not total)")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="Sampling temperature (was hardcoded 0.6)")
    parser.add_argument("--top_p", type=float, default=0.95,
                        help="Nucleus sampling top_p")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
