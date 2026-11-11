"""The nine query actions through which the agent reaches PVAtlas.

Each action is a typed tool. The model calls them as function calls, so every
model queries the environment in the same way. The four groups are the two
guideline searches, the five drug-record searches, the case-report search and
the MedDRA lookup.

What a query returns is a set of records, never free text. Each record carries
its passage, its source and a source identifier built from the real source
keys -- the organization, guideline and section for a guideline passage, the
graph node for a relation, the label section for a drug label -- and not from a
running counter. The same source therefore keeps the same identifier in every
turn of an episode, and an identifier that no query returned points at nothing.
That property is what makes the citation check in the reward meaningful.

Two rules of the episode constrain every query, and neither is a parameter the
model chooses:

  region   guideline searches keep the guidelines of the region of the case
           together with the ones tagged global, which come from ICH, CIOMS
           and WHO and are kept for every case. With no stated country the
           search covers all guidelines.
  date     every query returns only records dated before the date of the case:
           FAERS reports by receipt date, drug labels by effective date, and
           the reports of the marketing authorization holder by receipt date.
           See set_as_of_date below.

Guideline search runs in two stages so that a passage is always read inside the
guideline it belongs to: stage one keeps the ten best guidelines by description,
keyword and title score, stage two searches the sections of those ten with BM25
and MedCPT and reranks the candidates with the MedCPT cross encoder.

The tools are verl-compatible: BaseTool, OpenAIFunctionToolSchema, create and
execute.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import os
import os as _os
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)

# ============================================================================
# Constants
# ============================================================================

MAX_EVIDENCE_ITEMS = 20
# Display budget (full evidence pack across ALL sources, all items). Bumped
# from 8000 → 12000: at the prior cap a multi-section drug label + 2-3
# guidelines + a small KG often hit the global truncation, dropping later
# evidence (FAERS / KG additions appended last). 12k still fits comfortably
# within Qwen3 16k context after the system prompt + question.
MAX_DISPLAY_TEXT = 12000
MAX_SECTION_TEXT = 800
# Per-drug-label-section budget. Bumped from 1500 → 2500: drug-interaction
# tables and warnings_and_precautions sections routinely run 2000–3500 chars,
# and the prior 1500 cap was cutting mid-row through interaction matrices,
# stripping critical contraindication / risk-magnifier text. Pair this with
# `_truncate_at_sentence` (defined below) so the cut happens at a clean
# sentence break instead of mid-word.
MAX_LABEL_TEXT = 2500


# KG-edge verbalization templates. Turn a graph triple
# `SRC --[relation]--> TGT` into a natural-language sentence so (a) the reward's
# NLI cross-encoder can actually read it (it was trained on prose, not arrows) and
# (b) the model reads a clean clinical statement instead of ontology notation.
_KG_REL_TEMPLATES = {
    "synergistic interaction": "{s} has a synergistic interaction with {t}",
    "interacts with": "{s} interacts with {t}",
    "contraindication": "{s} is contraindicated in {t}",
    "adverse drug reaction": "{s} can cause {t} as an adverse reaction",
    "adverse_reaction": "{s} can cause {t} as an adverse reaction",
    "adverse_effect": "{s} can cause {t}",
    "side_effect": "{s} can cause {t} as a side effect",
    "causes": "{s} can cause {t}",
    "may_cause": "{s} may cause {t}",
    "has_adr": "{s} can cause the adverse reaction {t}",
    "phenotype present": "{s} is associated with the phenotype {t}",
    "associated with": "{s} is associated with {t}",
    "target": "{s} acts on the target {t}",
    "enzyme": "{s} is metabolized by the enzyme {t}",
    "transporter": "{s} is a substrate of the transporter {t}",
    "carrier": "{s} is carried by {t}",
    "substrate": "{s} is a substrate of {t}",
    "inhibitor": "{s} inhibits {t}",
    "agonist": "{s} is an agonist of {t}",
    "antagonist": "{s} is an antagonist of {t}",
    "blocker": "{s} blocks {t}",
    "modulator": "{s} modulates {t}",
    "indication": "{s} is indicated for {t}",
    "contains_guideline": "{s} contains the guideline {t}",
    "guideline_drug": "the guideline addresses the drug {t}",
    "guideline_disease": "the guideline addresses the condition {t}",
}


# Opaque, non-actionable entity identifiers (ChEMBL / dev codes / ZINC / raw CUI):
# a KG edge to "CHEMBL3185133" or "GW842166X" carries no PV-usable meaning — the model
# can't reason over an anonymous compound code. Drop such edges rather than surface
# fluent-but-useless facts ("Albuterol has a synergistic interaction with GW842166X").
_OPAQUE_ENTITY = re.compile(
    r"^(?:CHEMBL|SCHEMBL|ZINC|BDBM|DB)\d+$"     # database IDs
    r"|^[A-Z]{1,4}[- ]?\d{4,}[A-Z]?$"           # dev/compound codes e.g. GW842166X
    r"|^C\d{7}$",                                # raw UMLS CUI
    re.IGNORECASE,
)


def _is_opaque_entity(name: str) -> bool:
    n = (name or "").strip()
    return bool(n) and bool(_OPAQUE_ENTITY.match(n))


def _verbalize_kg_edge(src: str, rel: str, tgt: str, drop_opaque: bool = True) -> str:
    """Render a KG triple as a clinical sentence. With drop_opaque=True (default),
    returns "" when either endpoint is an opaque identifier so the caller skips the
    edge — right for ADJACENCY dumps where an opaque neighbor is just noise. Pass
    drop_opaque=False for MECHANISTIC PATHS, where a shared opaque node (e.g. a
    common target/enzyme both drugs act on) IS the interaction mechanism and must be
    kept. Falls back to 'SRC (rel) TGT' for relations without a template."""
    if drop_opaque and (_is_opaque_entity(src) or _is_opaque_entity(tgt)):
        return ""
    # PVIGIL_KG_DROP_UNTYPED_DDI=1 stops rendering untyped synergistic and
    # antagonistic interaction edges: 273k edges in the graph that carry no
    # mechanism and no confidence.
    #
    # Reading 30 wrong drug-interaction answers by hand, these edges repeatedly
    # flipped the model off a fact it had already cited correctly from the drug
    # label, and the pairs they return are visibly noisy. Edges that do carry a
    # mechanism type (enzyme, transporter, carrier, target) are kept.
    #
    # This is the single place every graph edge is rendered, which is why the
    # gate lives here. Filtering inside the retriever instead is bypassed by the
    # other query path, so the edges come back anyway and the gate looks broken.
    if _os.getenv("PVIGIL_KG_DROP_UNTYPED_DDI") == "1":
        _r = str(rel or "").strip().lower().replace("_", " ")
        if _r in ("synergistic interaction", "synergistic",
                  "antagonistic interaction", "antagonistic"):
            return ""
    s = (str(src or "").strip() or "?")
    t = (str(tgt or "").strip() or "?")
    r = str(rel or "").strip().lower()
    tmpl = _KG_REL_TEMPLATES.get(r)
    if tmpl:
        return tmpl.format(s=s, t=t) + "."
    r_disp = r.replace("_", " ") if r else "is related to"
    return f"{s} {r_disp} {t}."


_KG_HDR = re.compile(r"^\s*([A-Za-z_ ]+):\s*(.+?)\s*$")


def _normalize_kg_text(text: str) -> str:
    """Convert any arrow-triple KG text (e.g. from the server's subgraph renderer:
    'drug: X\\n  → synergistic interaction → Y') into verbalized prose sentences AND
    drop edges to opaque identifiers (ChEMBL/dev codes). A single chokepoint so KG
    item text is clean no matter which of the server's arrow renderers produced it —
    the tool's own edge loop already emits prose, but server-rendered adjacency blocks
    reach items[].text unverbalized. Header lines ('drug: NAME') set the implicit
    subject for arrow lines that start with '→'."""
    if not any(a in text for a in ("→", "->", "←", "<-")):
        return text
    subj = ""
    out = []
    for line in text.replace("->", "→").replace("<-", "←").splitlines():
        if "→" in line:                             # outgoing: (subj|src) → rel → tgt
            parts = [p.strip() for p in line.split("→")]
            parts[0] = parts[0].lstrip("-• ").strip()
            if len(parts) == 3:
                src = parts[0] or subj              # implicit subject when line starts with →
                v = _verbalize_kg_edge(src, parts[1], parts[2])
            elif len(parts) == 2:
                v = _verbalize_kg_edge(subj, parts[0], parts[1])
            else:
                out.append(line); continue
            if v:                                    # "" => opaque endpoint, drop the edge
                out.append("  - " + v)
        elif "←" in line:                           # incoming: tgt ← rel ← src == src → rel → tgt
            parts = [p.strip() for p in line.split("←")]
            parts[0] = parts[0].lstrip("-• ").strip()
            if len(parts) == 3:
                v = _verbalize_kg_edge(parts[2] or subj, parts[1], parts[0] or subj)
            elif len(parts) == 2:
                v = _verbalize_kg_edge(parts[1] or subj, parts[0], subj)
            else:
                out.append(line); continue
            if v:
                out.append("  - " + v)
        else:
            h = _KG_HDR.match(line)
            if h and len(h.group(1)) <= 24:
                subj = h.group(2).strip()
            out.append(line)
    return "\n".join(out)


def _truncate_at_sentence(text: str, limit: int) -> str:
    """Truncate ≤ limit chars, preferring a sentence/line/word boundary so
    drug-label sections don't get cut mid-word (the prior MAX_LABEL_TEXT slice
    had this problem). Appends "... [truncated]" when a cut is made so the
    model can tell the section was clipped and may need a follow-up retrieval.

    Boundary preference order (first one found in the [floor, limit] window
    wins; floor = 50% of `limit` to avoid throwing away most of the evidence):
      1. ". " or ".\n"  — end of sentence (preferred)
      2. "\n"           — end of line (table rows, bullets)
      3. " "            — end of word (last resort before raw cut)
      4. raw cut at `limit`
    """
    if not text or len(text) <= limit:
        return text
    head = text[:limit]
    floor = max(int(limit * 0.5), 1)
    cut = None
    for marker in (". ", ".\n", "\n", " "):
        idx = head.rfind(marker)
        if idx >= floor:
            cut = idx + len(marker.rstrip())  # keep the period if any
            break
    if cut is None:
        cut = limit
    return text[:cut].rstrip() + " ... [truncated]"

# Task type detection patterns → determines retrieval strategy
_TASK_PATTERNS = {
    "expectedness": re.compile(
        r"expected|unexpected|listed|unlisted|listedness|reference safety information|RSI|SmPC",
        re.I,
    ),
    "causality": re.compile(
        r"causality|causal.*relationship|causal.*assessment|WHO.?UMC|Naranjo|probable|possible.*cause",
        re.I,
    ),
    "dili": re.compile(
        r"RUCAM|drug.?induced liver|DILI|hepatotoxicity|hepatocellular|cholestatic|liver injury",
        re.I,
    ),
    "signal": re.compile(
        r"signal.*detect|signal.*priorit|signal.*valid|disproportionality|PRR|ROR|EBGM",
        re.I,
    ),
    "seriousness": re.compile(
        r"seriousness|serious.*assessment|life.?threatening|hospitali[sz]ation|disability|death.*criteria",
        re.I,
    ),
    "expedited_reporting": re.compile(
        r"expedited|15.?day|reporting.*timeline|clock.*start|reporting.*deadline",
        re.I,
    ),
    "meddra": re.compile(
        r"meddra|coding|preferred term|system organ class|SOC|HLT|HLGT|LLT",
        re.I,
    ),
    "case_validity": re.compile(
        r"ICSR|minimum criteria|valid.*report|case validity|identifiable.*patient|four.*element",
        re.I,
    ),
    "benefit_risk": re.compile(
        r"benefit.?risk|risk.*characteriz|risk.*management|RMP|REMS",
        re.I,
    ),
    "pregnancy": re.compile(
        r"pregnan|teratogen|fetal|embryo|breastfeed|lactat|childbearing",
        re.I,
    ),
    "pediatric": re.compile(
        r"pediatr|paediatr|child|neonat|infant|juvenile",
        re.I,
    ),
    "confounding": re.compile(
        r"confound|alternative.*explanation|concomitant.*drug|comorbid",
        re.I,
    ),
    "drug_interaction": re.compile(
        r"drug.*interact|DDI|CYP450|inhibitor|inducer|pharmacokinetic.*interact",
        re.I,
    ),
}

# For each task type, which guideline keywords to boost in stage 1
_TASK_GUIDELINE_BOOST = {
    "expectedness": [
        "expectedness", "expected adverse", "unexpected adverse", "reference safety information",
        "listed", "unlisted", "ICH E2A", "ICH E2D", "CIOMS", "SmPC", "company core data sheet",
    ],
    "causality": [
        "causality assessment", "WHO-UMC", "Naranjo", "causal relationship",
        "certain probable possible unlikely", "dechallenge rechallenge",
        "ICH E2A", "CIOMS", "temporal relationship",
    ],
    "dili": [
        "RUCAM", "Roussel Uclaf", "drug-induced liver injury", "DILI",
        "hepatotoxicity", "Hy's Law", "ALT bilirubin",
        "CIOMS DILI", "hepatocellular cholestatic",
    ],
    "signal": [
        "signal detection", "signal prioritization", "signal validation",
        "disproportionality", "PRR", "ROR", "EBGM", "information component",
        "CIOMS Working Group VIII", "signal management",
    ],
    "seriousness": [
        "seriousness criteria", "serious adverse event", "SAE",
        "death life-threatening hospitalization disability congenital anomaly",
        "ICH E2A", "ICH E2D", "medically important",
    ],
    "expedited_reporting": [
        "expedited reporting", "15-day report", "clock start",
        "individual case safety report", "SUSAR", "ICH E2A", "E2D",
        "reporting timeline", "regulatory submission",
    ],
    "meddra": [
        "MedDRA", "preferred term", "system organ class", "coding",
        "high level term", "standardised MedDRA queries", "SMQ",
    ],
    "case_validity": [
        "minimum criteria", "valid ICSR", "individual case safety report",
        "identifiable patient reporter", "suspect drug adverse reaction",
        "ICH E2B", "ICH E2D", "four elements", "case validity",
    ],
    "benefit_risk": [
        "benefit-risk", "risk characterization", "risk management plan",
        "RMP", "REMS", "PBRER", "PSUR", "periodic safety",
    ],
    "pregnancy": [
        "pregnancy safety", "teratogenicity", "fetal exposure",
        "pregnancy registry", "pregnancy category", "lactation",
    ],
    "pediatric": [
        "pediatric safety", "paediatric", "ICH E11",
        "pediatric use", "neonatal", "juvenile toxicity",
    ],
    "confounding": [
        "confounding factor", "alternative explanation", "concomitant medication",
        "comorbidity", "causality", "competing cause",
    ],
    "drug_interaction": [
        "drug-drug interaction", "DDI", "CYP450", "pharmacokinetic interaction",
        "enzyme inhibitor inducer", "drug interaction assessment",
    ],
}


# ============================================================================
# INN Normalization (RxNorm)
# ============================================================================

_inn_cache: Dict[str, Optional[str]] = {}
_inn_lock = threading.Lock()

# Common salt suffixes to strip
_SALT_PAT = re.compile(
    r"\s+(sodium|potassium|calcium|hydrochloride|bromide|sulphate|sulfate|"
    r"maleate|fumarate|tartrate|mesylate|besylate|acetate|phosphate|"
    r"succinate|citrate|dihydrate|monohydrate|hcl|dihydrochloride|"
    r"trifenatate|furoate|xinafoate|propionate|valerate)\b",
    re.IGNORECASE,
)


def _rxnorm_normalize(drug_name: str, timeout: int = 10) -> Optional[str]:
    """Normalize drug name to INN (ingredient) via RxNorm.

    Two-step lookup to handle brand names:
      1. approximateTerm → closest rxcui (may be brand, SBD, etc.)
      2. /rxcui/<id>/related?tty=IN → ingredient name (the real INN)

    If the found rxcui is already an ingredient (IN), properties.name is the INN.
    If it's a brand (BN/SBD/etc.), related-IN gives the ingredient.

    Cached on disk.
    """
    key = drug_name.strip().lower()
    # Guard: RxNorm's approximateTerm is an ENGLISH drug dictionary. When given
    # non-ASCII input (Cyrillic, accented European forms, CJK) it returns wild
    # fuzzy guesses unrelated to the actual drug. Skip normalization for these
    # — caller will fall back to the original string for DailyMed/openFDA search.
    _ascii = ''.join(c for c in key if c.isascii())
    if len(_ascii) < max(3, int(len(key) * 0.7)):
        with _inn_lock:
            _inn_cache[key] = None
        return None
    with _inn_lock:
        if key in _inn_cache:
            return _inn_cache[key]

    # Disk cache
    disk = _disk_cache_get("inn", key)
    if disk is not None:
        result = disk.get("inn")
        with _inn_lock:
            _inn_cache[key] = result
        return result

    enc = urllib.parse.quote(drug_name)
    try:
        # Step 1a: EXACT match via /rxcui.json?name=X (fast, no fuzzy).
        # Handles most real cases: brands (Coumadin, Advil), generics (warfarin,
        # ibuprofen), salt forms (warfarin sodium), and common non-English
        # spellings (paracétamol → same rxcui as acetaminophen).
        rxcui = ""
        try:
            url_exact = f"https://rxnav.nlm.nih.gov/REST/rxcui.json?name={enc}"
            with urllib.request.urlopen(url_exact, timeout=timeout) as resp:
                data_e = json.loads(resp.read())
                ids = (data_e.get("idGroup") or {}).get("rxnormId") or []
                if ids:
                    rxcui = ids[0]
        except Exception:
            pass

        # Step 1b: if exact missed, fall back to approximateTerm with a score
        # threshold. Real matches score ~10-13; clearly bogus inputs score ~5.
        # Threshold 7.0 rejects 'xxx-fake-drug' (5.3) but accepts legitimate
        # fuzzy hits like 'vioxx' (9.3) and 'paracétamol' (7.05).
        if not rxcui:
            url = f"https://rxnav.nlm.nih.gov/REST/approximateTerm.json?term={enc}&maxEntries=1"
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                data = json.loads(resp.read())
                candidates = data.get("approximateGroup", {}).get("candidate", [])
                if not candidates:
                    with _inn_lock:
                        _inn_cache[key] = None
                    return None
                score = float(candidates[0].get("score", 0) or 0)
                if score < 7.0:
                    logger.info("[_rxnorm_normalize] rejecting low-confidence fuzzy: %r score=%.2f",
                                drug_name, score)
                    with _inn_lock:
                        _inn_cache[key] = None
                    return None
                rxcui = candidates[0].get("rxcui", "")
                if not rxcui:
                    with _inn_lock:
                        _inn_cache[key] = None
                    return None

        # Step 2a: try /rxcui/<id>/related.json?tty=IN (get ingredient)
        inn: Optional[str] = None
        try:
            url_in = f"https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/related.json?tty=IN"
            with urllib.request.urlopen(url_in, timeout=timeout) as resp:
                data_in = json.loads(resp.read())
            concept_groups = (data_in.get("relatedGroup") or {}).get("conceptGroup") or []
            for grp in concept_groups:
                if grp.get("tty") == "IN":
                    props = grp.get("conceptProperties") or []
                    if props:
                        name = props[0].get("name", "").strip()
                        if name:
                            inn = name
                            break
        except Exception:
            pass

        # Step 2b: fallback to properties.name (works when rxcui is already IN)
        if not inn:
            url2 = f"https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/properties.json"
            with urllib.request.urlopen(url2, timeout=timeout) as resp:
                data2 = json.loads(resp.read())
                inn = (data2.get("properties") or {}).get("name", "")

        # Accept result if RxNorm returned a normalization different from input.
        # (Non-ASCII inputs were already filtered at entry — they produce wild
        # guesses. For ASCII inputs RxNorm is generally reliable for both
        # brand→INN (Coumadin→warfarin) and misspellings.)
        result = inn if inn and inn.lower() != key else None
        with _inn_lock:
            _inn_cache[key] = result
        # Only persist POSITIVE results to disk — never cache None/failures.
        if result:
            _disk_cache_set("inn", key, {"inn": result})
        return result
    except Exception:
        with _inn_lock:
            _inn_cache[key] = None
        # Do NOT persist failures to disk — only in-process cache.
        return None


def _get_drug_search_names(drug_name: str) -> List[str]:
    """Get list of name variants to try for drug label lookup."""
    names = []
    inn = _rxnorm_normalize(drug_name)
    if inn:
        names.append(inn)
    names.append(drug_name)
    stripped = _SALT_PAT.sub("", drug_name).strip()
    if stripped.lower() != drug_name.lower() and stripped not in names:
        names.append(stripped)
    return names


# ============================================================================
# Drug Label (DailyMed + openFDA direct)
# ============================================================================

_label_cache: Dict[str, str] = {}
_DISK_CACHE_DIR = os.path.join(os.path.dirname(__file__), ".api_cache")

# Render-version salt for the full tool-result disk cache ("tool" prefix). The cache
# key (see _retrieve_all_sync) is (tool_name, args, region, ks) with NO code awareness,
# so results cached before a rendering change are served forever — e.g. a warfarin+
# aspirin mechanism cached under the old forward-chain KG renderer kept surfacing the
# false "CYP2C19 is metabolized by ASPIRIN" long after the reverse-second-half fix.
# CHANGE THIS whenever KG verbalization, opaque-id dropping or interaction path
# rendering changes, so that every stale entry is bypassed and re-retrieved with
# the current code.
_RETRIEVER_RENDER_SALT = "meddra-hierarchy-keys"
# This is not a formality. The MedDRA hierarchy was emitted as separate PT, HLT,
# fields for some time without the salt being changed, stale entries keep
# feeding the pre-change rendering -- in that case a hierarchy that existed only
# inside a pipe-joined blob -- to both training and evaluation. Changing the
# salt costs one cold cache and fixes the silent part.

# ── The date rule of the episode ───────────────────────────────────────────
# Every query returns only records dated before the date of the case under
# assessment. This is a rule of the environment, not an argument the model
# passes, so it is deliberately absent from the tool schemas: the agent loop
# reads the date from the case and sets it here, and nothing the model writes
# can widen it.
#
# The date is part of every cache key below. Without that, one episode's
# ungated result would be served to an episode with an earlier case date, and
# the gate would be silently undone by a cache hit.
_AS_OF_DATE: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "pvigil_as_of_date", default="")


def set_as_of_date(value: Any) -> Any:
    """Set the date of the case for the queries that follow, in this context.

    Accepts "YYYY-MM-DD", "YYYYMMDD", a date or a datetime. Anything else, and
    an empty value, clears the rule, which leaves the queries ungated; the
    caller is expected to know whether that is acceptable. Returns the token
    that reset_as_of_date takes.
    """
    s = ""
    if hasattr(value, "strftime"):
        s = value.strftime("%Y%m%d")
    elif value:
        digits = "".join(ch for ch in str(value) if ch.isdigit())
        if len(digits) >= 8:
            s = digits[:8]
        elif len(digits) == 6:      # a month is enough to gate; take its end
            s = digits + "28"
        elif len(digits) == 4:
            s = digits + "1231"
    return _AS_OF_DATE.set(s)


def reset_as_of_date(token) -> None:
    _AS_OF_DATE.reset(token)


def get_as_of_date() -> str:
    """The active cutoff as YYYYMMDD, or "" when no rule is in force."""
    return _AS_OF_DATE.get()


def _faers_date_clause(existing_search: str) -> str:
    """Add the receipt-date bound to an openFDA search clause."""
    cutoff = get_as_of_date()
    if not cutoff:
        return existing_search
    bound = f"receivedate:[19000101+TO+{cutoff}]"
    return f"{existing_search}+AND+{bound}" if existing_search else bound


def _label_is_within_cutoff(label: Dict[str, Any]) -> bool:
    """True when a drug label took effect on or before the date of the case.

    openFDA gives effective_time as YYYYMMDD. A label with no effective_time is
    kept: dropping it would lose the label of every product whose record is
    incomplete, which is a larger error than including one that may be late.
    """
    cutoff = get_as_of_date()
    if not cutoff:
        return True
    eff = str(label.get("effective_time") or "").strip()
    if not eff.isdigit():
        return True
    return eff[:8] <= cutoff

# Concurrency limiter for external public APIs (DailyMed / openFDA / RxNorm).
# Under 48 RL workers, unbounded concurrency caused thundering-herd timeouts,
# which previously poisoned the disk cache with found=False entries.
# Cap in-flight external API calls to EXT_API_MAX_CONCURRENCY (default 8).
import threading as _threading
_EXT_API_SEM = _threading.BoundedSemaphore(
    value=int(os.getenv("EXT_API_MAX_CONCURRENCY", "8"))
)

# ============================================================================
# Local entity index fallback (for broken server-side CUI resolution)
# ============================================================================
# When the PVAtlas server's retrieve_subgraph_by_terms returns empty entities
# (e.g. because scispaCy isn't installed or UMLS_API_KEY isn't set), we fall
# back to direct by_name lookup against the entity pickle files. This gives
# the agent REAL K-prefixed KG items even when server resolution fails.
# Optional local fallback index. Unset -> the server-side resolution path is used
# alone. The index itself is NOT distributed (see guide/data.md); point this at a
# locally built PVAtlas entity index if you have one. Its major version must
# match the loaded graph, or edge-endpoint ids will not align.
_LOCAL_ENTITY_INDEX_DIR = os.getenv("PVATLAS_INDEX_DIR", "")
_local_entity_by_name: Dict[str, List[Dict[str, Any]]] = {}
# opaque-id → name map (drug_index['by_id']). The renderer previously
# threw away the id→name direction, so CHEMBL edge endpoints fell back to the raw
# id (dropped as opaque, or shown verbatim). This recovers ~90% with real names.
_local_entity_by_id: Dict[str, str] = {}


def _id2name(nid) -> str:
    """Resolve an opaque node id (e.g. CHEMBL1000) to its real name (CETIRIZINE)
    via drug_index['by_id']. Returns '' if unknown. Lazy-loads the index once."""
    if not _local_entity_loaded:
        try:
            _load_local_entity_indexes()
        except Exception:
            pass
    return _local_entity_by_id.get(str(nid), "")
_local_entity_lock = _threading.Lock()
_local_entity_loaded = False

# Common UK↔US drug name synonyms (INN vs USAN). The PVAtlas drug_index uses
# USAN names (acetaminophen, not paracetamol), so UK-style queries from the
# model need translation. This list covers the most common drugs seen in
# spontaneous reports from UK/EU cases.
_DRUG_SYNONYMS = {
    "paracetamol": "acetaminophen",
    "adrenaline": "epinephrine",
    "noradrenaline": "norepinephrine",
    "salbutamol": "albuterol",
    "salmeterol/fluticasone": "fluticasone/salmeterol",
    "lignocaine": "lidocaine",
    "frusemide": "furosemide",
    "amphetamine": "amfetamine",
    "phenobarbitone": "phenobarbital",
    "pethidine": "meperidine",
    "glyceryl trinitrate": "nitroglycerin",
    "cyclosporin": "cyclosporine",
    "cholecalciferol": "colecalciferol",  # rare reverse case
}

# Common UK→US medical spelling differences. Used to retry lookup if the
# original spelling misses in disease/symptom/phenotype indexes.
_UK_US_SPELLING_SUFFIXES = [
    ("oedema", "edema"),
    ("oestrog", "estrog"),   # oestrogen → estrogen
    ("oesopha", "esopha"),   # oesophageal → esophageal
    ("haem", "hem"),         # haematuria → hematuria, haematoma → hematoma
    ("aemia", "emia"),       # generic: hypertriglyceridaemia → hypertriglyceridemia, hypoglycaemia, anaemia, etc.
    ("aemic", "emic"),       # hyperglycaemic → hyperglycemic
    ("tumour", "tumor"),
    ("colour", "color"),
    ("paediatric", "pediatric"),
    ("caesarean", "cesarean"),
    ("diarrhoea", "diarrhea"),
    ("dyspnoea", "dyspnea"),
    ("oea", "ea"),           # generic: diarrhoea, dyspnoea, gonorrhoea, amenorrhoea
    ("pyrexia", "fever"),
    ("odyn", "dyn"),         # some odyn/dyn confusion
]


def _normalize_term(term: str) -> List[str]:
    """Generate variants of a term for fallback lookup.
    Returns an ordered list starting with the original term."""
    out = [term]
    low = term.lower().strip()

    # Drug synonym (exact lowercase match)
    if low in _DRUG_SYNONYMS:
        out.append(_DRUG_SYNONYMS[low])

    # UK ↔ US spelling substitutions. Apply EITHER direction, not both:
    # if the UK form's substring is present, generate US; otherwise try the
    # reverse. Applying both on a term that already contains the UK substring
    # (e.g. 'dyspnoea' has both 'oe' and 'e') produces garbage like 'dyspnooea'.
    for uk, us in _UK_US_SPELLING_SUFFIXES:
        if uk in low:
            out.append(low.replace(uk, us))
        elif us in low and us != uk:
            out.append(low.replace(us, uk))

    # Dedupe preserving order
    seen = set()
    result = []
    for t in out:
        k = t.lower().strip()
        if k and k not in seen:
            seen.add(k)
            result.append(t)
    return result

def _load_local_entity_indexes() -> None:
    """Lazy-load drug/disease/symptom/adverse_event indexes from pickle files.
    Builds a unified by_name → [{node_id, node_name, entity_type}] lookup.
    Thread-safe; runs at most once per process."""
    global _local_entity_loaded
    if _local_entity_loaded:
        return
    with _local_entity_lock:
        if _local_entity_loaded:
            return
        import pickle
        index_files = {
            "drug": "drug_index.pkl",
            "disease": "disease_index.pkl",
            "symptom": "symptom_index.pkl",
            "adverse_event": "adverse_event_index.pkl",
            "phenotype": "phenotype_index.pkl",
        }
        merged: Dict[str, List[Dict[str, Any]]] = {}
        for etype, fname in index_files.items():
            path = os.path.join(_LOCAL_ENTITY_INDEX_DIR, fname)
            if not os.path.exists(path):
                continue
            try:
                with open(path, "rb") as f:
                    idx = pickle.load(f)
            except Exception as e:
                logger.warning("[local_entity] failed to load %s: %s", fname, e)
                continue
            if not isinstance(idx, dict):
                continue
            by_name = idx.get("by_name", {})
            by_id = idx.get("by_id", {})
            # build the id→name direction too (drug_index['by_id']), so
            # CHEMBL/opaque edge endpoints resolve to real drug names instead of
            # falling back to the raw id. ~90% of CHEMBL drug nodes have a name here.
            if isinstance(by_id, dict):
                for _nid, _info in by_id.items():
                    _nm = (_info.get("node_name") or _info.get("name") or "") if isinstance(_info, dict) else ""
                    if _nm and str(_nm) != str(_nid):
                        _local_entity_by_id[str(_nid)] = str(_nm)
            for name_key, node_ids in by_name.items():
                key = str(name_key).lower().strip()
                if not key:
                    continue
                for nid in node_ids:
                    info = by_id.get(nid, {}) if isinstance(by_id, dict) else {}
                    display_name = info.get("name") or info.get("node_name") or name_key
                    entry = {
                        "node_id": nid,
                        "entity_id": nid,
                        "node_name": str(display_name),
                        "name": str(display_name),
                        "entity_type": etype,
                        "cui": info.get("cui", ""),
                    }
                    merged.setdefault(key, []).append(entry)
        _local_entity_by_name.update(merged)
        _local_entity_loaded = True
        logger.info("[local_entity] loaded %d unique names from %s",
                    len(_local_entity_by_name), _LOCAL_ENTITY_INDEX_DIR)


def _local_entity_lookup(terms: List[str], max_per_term: int = 1) -> List[Dict[str, Any]]:
    """Look up terms in local entity indexes (client-side fallback).

    Lookup strategy per term (stop at first hit):
      1. Exact lowercase match on original term
      2. Hardcoded drug synonyms (e.g. paracetamol → acetaminophen)
      3. UK↔US spelling variants (e.g. dyspnoea → dyspnea, oedema → edema)
      4. RxNorm INN normalization (handles any drug brand/international name
         that isn't in hardcoded map — paracetamol, salbutamol, frusemide, etc.
         all automatically map to their USAN INN via NLM RxNorm API, then
         looked up in drug_index. Disk-cached so no repeat HTTP cost.)
      5. Substring match as last resort

    Returns entries matching format expected by _format_evidence_pack.
    """
    if not terms:
        return []
    try:
        _load_local_entity_indexes()
    except Exception as e:
        logger.warning("[local_entity] load failed: %s", e)
        return []
    if not _local_entity_by_name:
        return []

    out: List[Dict[str, Any]] = []
    seen_ids: set = set()

    def _try_lookup(candidate: str) -> List[Dict[str, Any]]:
        key = candidate.lower().strip()
        if not key:
            return []
        return _local_entity_by_name.get(key, [])

    for term in terms:
        entries: List[Dict[str, Any]] = []

        # Strategy 1-3: original + hardcoded synonyms + UK↔US spelling
        for variant in _normalize_term(term):
            entries = _try_lookup(variant)
            if entries:
                break

        # Strategy 4: RxNorm INN fallback. Uses existing _get_drug_search_names
        # which does RxNorm approximateTerm → properties.name, disk-cached.
        # Skip for very short or already-found terms.
        if not entries and len(term) >= 3:
            try:
                rx_names = _get_drug_search_names(term)
            except Exception:
                rx_names = []
            for rx_name in rx_names:
                # _get_drug_search_names returns [INN, original, stripped] —
                # we already tried "original" in strategy 1, so only try
                # variants that differ from the original
                if rx_name.lower().strip() == term.lower().strip():
                    continue
                entries = _try_lookup(rx_name)
                if entries:
                    break
                # Also try any UK↔US variants of the INN-normalized name
                for v in _normalize_term(rx_name):
                    entries = _try_lookup(v)
                    if entries:
                        break
                if entries:
                    break

        # Strategy 5: COMBO DRUG SPLITTING.
        # "Fluticasone furoate+Vilanterol" → ["Fluticasone furoate", "Vilanterol"]
        # → look up each component separately → merge results.
        if not entries and any(sep in term for sep in ["+", " and ", "/", ","]):
            import re as _re_split
            parts = _re_split.split(r'\s*[+/,]\s*|\s+and\s+', term)
            for part in parts:
                part = part.strip()
                if len(part) < 3:
                    continue
                # Try full lookup chain for each component
                for variant in _normalize_term(part):
                    component_entries = _try_lookup(variant)
                    if component_entries:
                        entries.extend(component_entries[:1])  # take top-1 per component
                        break
                if not entries:
                    # RxNorm fallback for this component
                    try:
                        rx_names = _get_drug_search_names(part)
                    except Exception:
                        rx_names = []
                    for rx_name in rx_names:
                        if rx_name.lower().strip() == part.lower().strip():
                            continue
                        component_entries = _try_lookup(rx_name)
                        if component_entries:
                            entries.extend(component_entries[:1])
                            break

        # Strategy 6: substring fallback (last resort).
        # For DRUG names: strict (≥60% overlap) to avoid false positives.
        # For DISEASE/SYMPTOM: relaxed (≥40% overlap) because medical terms
        # often use abbreviated forms ("diabetes" = "diabetes mellitus",
        # "QT prolongation" = "prolonged qt interval").
        if not entries and len(term) >= 4:
            key = term.lower().strip()
            best_match = None
            best_overlap = 0
            best_type = ""
            for k, v in _local_entity_by_name.items():
                if len(k) < 4:
                    continue
                etype = v[0].get("entity_type", "") if v else ""
                # Relaxed threshold for diseases/symptoms/phenotypes
                min_overlap = 0.4 if etype in ("disease", "phenotype", "symptom", "adverse_event") else 0.6
                if key in k:
                    overlap = len(key) / len(k)
                    if overlap >= min_overlap and overlap > best_overlap:
                        best_match = v
                        best_overlap = overlap
                        best_type = etype
                elif k in key and len(k) >= 5:
                    overlap = len(k) / len(key)
                    if overlap >= min_overlap and overlap > best_overlap:
                        best_match = v
                        best_overlap = overlap
                        best_type = etype
            if best_match:
                entries = best_match

        for e in entries[:max_per_term]:
            nid = e.get("node_id")
            if nid and nid not in seen_ids:
                seen_ids.add(nid)
                out.append(e)
    return out


def _disk_cache_get(prefix: str, key: str):
    path = os.path.join(_DISK_CACHE_DIR, f"{prefix}_{hashlib.sha256(key.encode()).hexdigest()[:16]}.json")
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return None


def _disk_cache_set(prefix: str, key: str, value):
    os.makedirs(_DISK_CACHE_DIR, exist_ok=True)
    path = os.path.join(_DISK_CACHE_DIR, f"{prefix}_{hashlib.sha256(key.encode()).hexdigest()[:16]}.json")
    try:
        with open(path, "w") as f:
            json.dump(value, f)
    except Exception:
        pass

_LOINC = {
    "adverse_reactions": "34084-4", "drug_interactions": "34073-7",
    "warnings_and_precautions": "43685-7", "warnings": "34071-1",
    "contraindications": "34070-3", "pregnancy": "42228-7",
    "indications_and_usage": "34067-9", "boxed_warning": "34066-1",
    "pediatric": "34081-0", "geriatric": "34082-8",
    "clinical_pharmacology": "34090-1",
    # These codes were read off real SPL XML, not recalled from memory. Without
    # them the matching tools degrade silently into "return the whole label".
    "use_in_specific_populations": "43684-0",
    "description": "34089-3",
    "clinical_studies": "34092-7",
    "overdosage": "34088-5",
    "dosage_and_administration": "34068-7",
    "nonclinical_toxicology": "43680-8",
    # PLR labels nest pediatric and geriatric use under 43684-0; only the older
    # label format has them as separate sections. The tool names end in _use, so
    # aliases are given here to keep the suffix and the key aligned.
    "pediatric_use": "34081-0",
    "geriatric_use": "34082-8",
}
_LOINC_REV = {v: k for k, v in _LOINC.items()}


def _clean_xml(elem) -> str:
    texts = []
    if elem.text:
        texts.append(elem.text.strip())
    for child in elem:
        texts.append(_clean_xml(child))
        if child.tail:
            texts.append(child.tail.strip())
    return " ".join(t for t in texts if t)


# Optionally attach the boxed warning to every label retrieval.
def _ext_with_boxed(sections):
    """Add boxed_warning to the requested section list when
    PVIGIL_LABEL_WITH_BOXED=1. fetch_drug_label already takes a list, so this is
    purely additive and does not change what the requested sections return."""
    if os.environ.get("PVIGIL_LABEL_WITH_BOXED", "0") != "1":
        return sections
    out = list(sections or [])
    if "boxed_warning" not in out:
        out.append("boxed_warning")
    return out


def fetch_drug_label(drug_name: str, sections: Optional[List[str]] = None,
                     timeout: int = 30) -> Dict[str, Any]:
    """Fetch drug label from DailyMed (primary) + openFDA (fallback).
    Returns dict with 'found', 'drug_name', 'inn', 'sections', 'display_text'.

    Robustness:
      - Positive disk cache ONLY (never return cached {"found": False}).
      - Concurrency-limited via _EXT_API_SEM (avoid thundering-herd).
      - Up to 2 retries on transient network errors (1s, 2s backoff).
    """
    import xml.etree.ElementTree as ET
    import time as _time

    if sections is None:
        sections = ["adverse_reactions"]
    if "all" in sections:
        sections = list(_LOINC.keys())

    # Reject empty / whitespace-only drug names early — don't hit cache or API.
    # Otherwise a prior buggy run may have cached found=True for key '|...'
    # (poisoned entry), which would then be served for every empty-drug call.
    if not drug_name or not drug_name.strip():
        return {"found": False, "drug_name": drug_name, "inn": "", "sections": {}}

    cache_key = f"{drug_name.lower()}|{','.join(sorted(sections))}"
    if cache_key in _label_cache:
        return _label_cache[cache_key]
    # Only trust POSITIVE disk cache entries that look valid.
    disk = _disk_cache_get("label", cache_key)
    if (disk is not None and disk.get("found")
            and disk.get("drug_name", "").strip()
            and disk.get("sections")):
        _label_cache[cache_key] = disk
        return disk

    search_names = _get_drug_search_names(drug_name)
    inn_used = search_names[0] if len(search_names) > 1 else drug_name

    # Track service errors across all HTTP attempts. service_errors[] collects
    # 5xx / timeout / network failures (transient); 4xx returns are NOT recorded
    # because they mean "resource not in upstream" (genuine no-match). When the
    # final {"found": False} is returned: if service_errors is empty → genuine
    # "no match"; if non-empty → transient service failure and the agent should
    # retry or try another tool rather than treat this as "no data".
    # `service_errors.append(...)` mutates the closure binding without needing
    # `nonlocal`; do not introduce assignment-style counters here.
    service_errors: List[str] = []

    def _http_get_json_with_retry(url: str, headers: dict, timeout_s: int, retries: int = 2):
        """GET a URL under the external-API semaphore with exponential backoff.

        Only retries transient failures (timeouts, 5xx, connection errors).
        4xx responses (404 Not Found, etc.) are treated as permanent — the
        resource genuinely doesn't exist, retrying wastes time. Returns None
        on any final failure (4xx or retries-exhausted transient).
        """
        last_exc = None
        for attempt in range(retries + 1):
            try:
                with _EXT_API_SEM:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        return json.loads(resp.read())
            except urllib.error.HTTPError as he:
                # 4xx = permanent "not in upstream" → no retry, NOT a service error
                if 400 <= he.code < 500:
                    return None
                last_exc = he
            except Exception as e:
                last_exc = e
            if attempt < retries:
                _time.sleep(1.0 * (2 ** attempt))  # 1s, 2s
        logger.warning("DailyMed/openFDA fetch failed after %d retries: %s: %s",
                       retries, type(last_exc).__name__ if last_exc else "?", last_exc)
        if last_exc is not None:
            service_errors.append(f"{type(last_exc).__name__}: {last_exc}")
        return None

    # ── Try DailyMed with SETID ITERATION ──
    # The first setid DailyMed returns is often an OTC/consumer SPL that
    # omits the 34084-4 (adverse_reactions) section. We must iterate through
    # the top N setids until we find one with the requested LOINC code(s).
    # Cap XML fetches per search_name at _MAX_SPL_TRIES to bound cost.
    _unknown = [x for x in sections if x not in _LOINC]
    if _unknown:
        # Silent fallback was the trap when the fine-grained tools were split out:
        # an unrecognised key returned every section with no error at all, so the
        # split bought nothing. Keep the fallback, since the tool must not simply
        # fail, but leave a trace.
        logger.warning("[fetch_drug_label] UNKNOWN section key(s) %s — falling back to ALL "
                       "sections; the fine-grained tool is a NO-OP for these", _unknown)
    requested_codes = {_LOINC[s] for s in sections if s in _LOINC}
    if not requested_codes:
        requested_codes = set(_LOINC.values())
    _MAX_SPL_TRIES = 5
    _SPL_PAGESIZE = 5

    def _fetch_and_parse_spl(setid: str):
        """Fetch SPL XML for setid, return dict of found_sections (may be empty)."""
        xml_url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"
        xml_text = None
        last_xml_exc = None
        import time as _time2
        for _a in range(3):
            try:
                with _EXT_API_SEM:
                    with urllib.request.urlopen(xml_url, timeout=40) as resp:
                        xml_text = resp.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as he:
                # 4xx = setid not in DailyMed; not a service error.
                if 400 <= he.code < 500:
                    last_xml_exc = None
                    break
                last_xml_exc = he
                if _a < 2:
                    _time2.sleep(1.0 * (2 ** _a))
                else:
                    logger.warning("DailyMed SPL XML fetch failed for setid=%s: %s", setid, he)
            except Exception as _e:
                last_xml_exc = _e
                if _a < 2:
                    _time2.sleep(1.0 * (2 ** _a))
                else:
                    logger.warning("DailyMed SPL XML fetch failed for setid=%s: %s", setid, _e)
        if xml_text is None:
            # Surface persistent transient failures (e.g. SPL service down) so
            # callers downstream can show "service error" instead of "no data".
            if last_xml_exc is not None:
                service_errors.append(
                    f"DailyMed SPL setid={setid}: {type(last_xml_exc).__name__}: {last_xml_exc}"
                )
            return None, {}
        try:
            ns_match = re.search(r'xmlns="([^"]+)"', xml_text)
            ns_prefix = "{" + ns_match.group(1) + "}" if ns_match else ""
            root = ET.fromstring(xml_text)
            found_sections = {}
            for component in root.iter(f"{ns_prefix}component"):
                for sec_elem in component.iter(f"{ns_prefix}section"):
                    code_elem = sec_elem.find(f"{ns_prefix}code")
                    if code_elem is None:
                        continue
                    loinc = code_elem.get("code", "")
                    if loinc not in requested_codes:
                        continue
                    sec_name = _LOINC_REV.get(loinc, loinc)
                    if sec_name in found_sections:
                        continue
                    text = _clean_xml(sec_elem)[:MAX_LABEL_TEXT * 2]
                    found_sections[sec_name] = text
            return xml_text, found_sections
        except Exception as e:
            logger.warning("SPL XML parse failed for setid=%s: %s", setid, e)
            return xml_text, {}

    for name in search_names:
        enc = urllib.parse.quote(name, safe="")
        url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?drug_name={enc}&pagesize={_SPL_PAGESIZE}"
        data = _http_get_json_with_retry(url, {"Accept": "application/json"}, timeout)
        if data is None:
            continue
        results = data.get("data", [])
        if not results:
            continue
        for i, entry in enumerate(results[:_MAX_SPL_TRIES]):
            setid = entry.get("setid")
            if not setid:
                continue
            _xml, found_sections = _fetch_and_parse_spl(setid)
            if found_sections:
                result = {
                    "found": True,
                    "drug_name": drug_name,
                    "inn": inn_used,
                    "source": "DailyMed",
                    "sections": found_sections,
                    "setid_rank": i,  # useful debug: which SPL hit was used
                }
                _label_cache[cache_key] = result; _disk_cache_set("label", cache_key, result)
                return result
        # This search_name's top setids all missed the LOINCs → try next name

    # ── Fallback: openFDA (semaphore-limited + retry, Rx-filtered) ──
    # Two-pass strategy:
    #   Pass 1: filter by product_type="HUMAN PRESCRIPTION DRUG"
    #           (prescription labels have adverse_reactions / drug_interactions etc.)
    #   Pass 2: no product_type filter (covers drugs without Rx label, e.g. pure OTC)
    # Iterate top 5 results each pass until one has the requested sections.
    def _query_openfda(name: str, field: str, rx_only: bool, limit: int = 5):
        # Build search query. openFDA requires URL-encoded search string with
        # AND-separated clauses joined by "+AND+".
        name_enc = urllib.parse.quote(name)
        if rx_only:
            q = f'{field}:"{name_enc}"+AND+openfda.product_type:"HUMAN+PRESCRIPTION+DRUG"'
        else:
            q = f'{field}:"{name_enc}"'
        url = f"https://api.fda.gov/drug/label.json?search={q}&limit={limit}"
        data = _http_get_json_with_retry(url, {"User-Agent": "PVigil"}, timeout)
        if data and get_as_of_date():
            kept = [r for r in (data.get("results") or [])
                    if _label_is_within_cutoff(r)]
            data = dict(data, results=kept)
        return data

    def _extract_sections_from_openfda(label: Dict) -> Dict[str, str]:
        out = {}
        for sec in sections:
            val = label.get(sec)
            if val:
                text = " ".join(val) if isinstance(val, list) else str(val)
                text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text).strip()[:MAX_LABEL_TEXT * 2]
                if text:
                    out[sec] = text
        return out

    for rx_only in (True, False):
        for name in search_names:
            for field in ("openfda.generic_name", "openfda.brand_name"):
                data = _query_openfda(name, field, rx_only=rx_only, limit=5)
                if data is None:
                    continue
                try:
                    results = data.get("results", [])
                    for label in results:
                        found_sections = _extract_sections_from_openfda(label)
                        if not found_sections:
                            continue
                        openfda = label.get("openfda", {})
                        result = {
                            "found": True,
                            "drug_name": drug_name,
                            "inn": ", ".join(openfda.get("generic_name", [])[:2]) or inn_used,
                            "source": "openFDA" + ("+Rx" if rx_only else ""),
                            "sections": found_sections,
                        }
                        _label_cache[cache_key] = result
                        _disk_cache_set("label", cache_key, result)
                        return result
                except Exception as _e:
                    logger.warning("openFDA parse error for %s: %s", name, _e)
                    continue

    result = {"found": False, "drug_name": drug_name, "inn": inn_used, "sections": {}}
    # If every upstream call hit a transient (5xx/timeout/network) failure,
    # tell downstream so it can show "service error" instead of conflating
    # "API was down" with "drug truly absent". When service_errors is empty
    # this is a genuine no-match (got responses, no data).
    if service_errors:
        # Cap to ~3 messages so the evidence-pack header stays readable.
        result["errors"] = service_errors[:3]
    # Only cache in-process (avoid hammering API within the same run),
    # but NEVER persist negative results to disk: a transient outage would
    # otherwise be cached as "nothing exists". Also do NOT cache when service
    # errors occurred: the next call should re-attempt instead of replaying
    # a transient failure.
    if not service_errors:
        _label_cache[cache_key] = result
    return result


# ============================================================================
# Task Detection
# ============================================================================

# Map long task names onto the short keys used by _TASK_GUIDELINE_BOOST.
# The boost table is keyed by 13 short names while the detector returns long
# ones (the server's rule-section lookup uses long names). Without this map the
# boost silently does nothing.
_LONG2SHORT_TASK = {
    "expectedness_assessment": "expectedness", "causality_assessment": "causality",
    "dili_assessment": "dili", "seriousness_assessment": "seriousness",
    "expedited_reporting": "expedited_reporting", "meddra_coding": "meddra",
    "case_validity": "case_validity", "benefit_risk_assessment": "benefit_risk",
    "pregnancy_safety": "pregnancy", "pediatric_assessment": "pediatric",
    "confounding_analysis": "confounding",
    "drug_interaction_assessment": "drug_interaction",
    "signal_detection": "signal", "signal_validation": "signal",
    "signal_prioritization": "signal",
}

_EXT_TASK_DETECT = None


def _ext_task_detect():
    """Task classifier that reads only the question text and no label at all.
    Falls back to the built-in table if the external pack fails to load."""
    global _EXT_TASK_DETECT
    if _EXT_TASK_DETECT is None:
        try:
            _d = os.environ.get("PVIGIL_EXT_DIR", "")
            if not _d:
                raise ImportError(
                    "PVIGIL_EXT_DIR is not set. The optional tool pack ships in the PVAtlas "
                    "repository (tools/); set PVIGIL_EXT_DIR to that directory. "
                    "Falling back to the built-in task table.")
            _p = os.path.join(_d, "src")
            if _p not in sys.path:
                sys.path.insert(0, _p)
            from task_detect import detect_task_type
            _EXT_TASK_DETECT = detect_task_type
            logger.warning("[ext] task detector loaded (21 patterns, long names)")
        except Exception as e:
            logger.warning("task detector failed to load (%s); using the built-in table", e)
            _EXT_TASK_DETECT = False
    return _EXT_TASK_DETECT


def detect_task_type(question: str, query: str = "") -> Optional[str]:
    """Detect PV task type from question and/or tool query text.

    The external pack provides 21 patterns and returns the long activity names;
    the built-in table has fewer patterns and short names, and some activities
    have no pattern at all, so it declines to decide or decides wrongly far more
    often.

    Either way a large share of its answers are wrong, so this MUST NOT be the
    only basis for routing an authoritative rule: attaching the wrong rule is
    worse than attaching none. The clean route is to let the model state its own
    task_type.

    The classifier reads question text only and never touches a label; labels are
    used solely to score it offline. PVIGIL_TASK_DETECT_EXT=0 restores the
    built-in table.
    """
    combined = f"{question} {query}".strip()
    if os.environ.get("PVIGIL_TASK_DETECT_EXT", "1") == "1":
        fn = _ext_task_detect()
        if fn:
            t = fn(combined)
            if t:
                return t
            return None
    for task_type, pattern in _TASK_PATTERNS.items():
        if pattern.search(combined):
            return task_type
    return None


def is_pv_query(question: str, query: str = "") -> bool:
    """Return True if the query is about a PV topic (should search PV guidelines)."""
    return detect_task_type(question, query) is not None


# ============================================================================
# Two-Stage Guideline Retrieval
# ============================================================================

async def _retrieve_guidelines_two_stage(
    http_client,
    server_url: str,
    query: str,
    question: str = "",
    top_k: int = 8,
    region: str = "ALL",
    task_type: Optional[str] = None,
    scope: Optional[str] = None,
    organization: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    TRUE two-stage guideline retrieval:
      Stage 1: /match_guidelines — match query against guideline descriptions
               → select top N relevant guidelines
      Stage 2: /search_sections_in_guidelines — search sections ONLY within
               those selected guidelines
               → return top K sections

    Falls back to /retrieve_two_stage (server-side two-stage) then to
    standard /retrieve_section if new endpoints are unavailable.
    """

    # NOTE: this function belongs to the async retrieve_records path and is NOT on
    # execute()'s call chain (the live path is _retrieve_all_sync_impl ->
    # POST /retrieve_two_stage). Change filtering logic there, not here.
    # ── Determine guideline_type filter ──
    # Do NOT hard-filter by guideline_type. PV tasks may also need clinical
    # guidelines (e.g., disease natural history for causality, hepatology for
    # DILI, therapeutic context for benefit-risk). Let semantic search rank
    # relevance — PV queries will naturally match PV guidelines first.
    guideline_type = None

    # ── Build boost queries for stage 1 ──
    boost_queries = []
    _bk = _LONG2SHORT_TASK.get(task_type, task_type)
    if _bk and _bk in _TASK_GUIDELINE_BOOST:
        boost_terms = _TASK_GUIDELINE_BOOST[_bk]
        for i in range(0, min(len(boost_terms), 9), 3):
            boost_queries.append(" ".join(boost_terms[i:i+3]))

    # ── /retrieve_section: single-stage hybrid search (BM25 + FAISS + cross-encoder) ──
    # Proven reliable over 63k calls in training. Two-stage is too heavy for
    # concurrent RL training (8 workers); use it in inference/benchmark instead.
    # The server does not accept organization on this route, so it is filtered
    # client side. That means over-fetching: cutting to top_k by relevance first
    # and only then filtering by organization would usually come back empty.
    # The server caps top_k at 50.
    _fetch_k = min(50, max(top_k, top_k * 5)) if organization else top_k
    try:
        resp = await http_client.post(
            f"{server_url}/retrieve_section",
            json={
                "query": query,
                "top_k": _fetch_k,
                "guideline_type": guideline_type,
                "region": region if region != "GLOBAL" else None,
                # scope used not to be sent at all, so the global-only variant lost
                # its scope at the HTTP boundary even though the server accepts it.
                "scope": scope or None,
                "task_type": task_type,   # boosts task-relevant guidelines
                # The rules of the episode. The server filters the reports it
                # holds by receipt date; a server that does not know the field
                # ignores it.
                "as_of_date": get_as_of_date() or None,
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", data.get("sections", []))
        if organization:
            _want = str(organization).strip().upper()
            _kept = [r for r in results
                     if str((r or {}).get("organization", "")).strip().upper() == _want]
            if _kept:
                logger.info("organization=%s filtered client side: %d/%d kept",
                            organization, len(_kept), len(results))
                results = _kept
            else:
                # Do not fail silently: this organization has nothing in this
                # candidate set. Return the unfiltered results rather than an
                # empty set, but log it -- an empty return reads to the model as
                # "no such rule exists".
                logger.warning("organization=%s matched 0 of %d candidates; "
                               "returning unfiltered results",
                               organization, len(results))
        if results:
            logger.info(f"Single-stage fallback: {len(results)} sections")
        return results[:top_k]
    except Exception as e:
        logger.warning(f"All guideline retrieval methods failed: {type(e).__name__}: {e}")
        return []


# ============================================================================
# Entity Resolution (uses ALL entity indexes: drug, disease, phenotype, etc.)
# ============================================================================

async def _resolve_entities(
    http_client,
    server_url: str,
    terms: List[str],
) -> List[Dict[str, Any]]:
    """Resolve medical terms to entities using PVAtlas entity indexes.

    Priority:
      1. /get_node_ids_by_terms — term → CUI (via scispaCy/UMLS/KG by_name) → node_id
         This is the MOST ACCURATE path: uses CUI codes for precise entity mapping.
      2. /retrieve_entity_by_query — FAISS semantic search (ONLY as fallback
         for terms that CUI resolution completely missed)

    The CUI-based path is authoritative. FAISS semantic search is only used to
    recover entities when CUI resolution returns nothing (e.g., misspellings,
    brand names not in UMLS, abbreviations)."""
    if not terms:
        return []

    all_entities = []
    seen_ids = set()
    resolved_terms = set()  # Track which terms CUI resolution succeeded for

    # ── Primary: CUI-based resolution (authoritative) ──
    try:
        resp = await http_client.post(
            f"{server_url}/get_node_ids_by_terms",
            json={"terms": terms[:8]},
            timeout=20.0,
        )
        resp.raise_for_status()
        data = resp.json()
        for ent in data.get("entities", []):
            eid = ent.get("node_id", ent.get("entity_id", ""))
            if eid and eid not in seen_ids:
                seen_ids.add(eid)
                all_entities.append(ent)
                # Mark the term as resolved
                node_name = (ent.get("node_name", "") or "").lower()
                for t in terms:
                    if t.lower() in node_name or node_name in t.lower():
                        resolved_terms.add(t.lower())
    except Exception as e:
        logger.warning(f"CUI-based entity resolution failed: {e}")

    # ── Fallback: FAISS semantic search ONLY for unresolved terms ──
    unresolved = [t for t in terms[:6] if t.lower() not in resolved_terms]
    if unresolved:
        for term in unresolved[:3]:
            try:
                resp = await http_client.post(
                    f"{server_url}/retrieve_entity_by_query",
                    json={"query": term, "top_k": 2},
                    timeout=10.0,
                )
                resp.raise_for_status()
                for ent in resp.json().get("results", []):
                    eid = ent.get("node_id", ent.get("entity_id", ""))
                    if eid and eid not in seen_ids:
                        seen_ids.add(eid)
                        all_entities.append(ent)
            except Exception:
                pass

    return all_entities


# ============================================================================
# Subgraph Retrieval
# ============================================================================

async def _retrieve_subgraph(
    http_client,
    server_url: str,
    terms: List[str],
    entities: Optional[List[Dict]] = None,
    max_nodes: int = 30,
    max_edges: int = 40,
    radius: int = 1,
) -> Dict[str, Any]:
    """Retrieve KG subgraph. If entities already resolved, use their node_ids directly
    via /retrieve_subgraph (more precise). Otherwise fall back to /retrieve_subgraph_by_terms."""
    if not terms and not entities:
        return {"entities": [], "subgraph": {}}

    # If we have resolved entities, use their node_ids directly
    if entities:
        node_ids = [e.get("node_id", e.get("entity_id", "")) for e in entities if e.get("node_id") or e.get("entity_id")]
        if node_ids:
            try:
                resp = await http_client.post(
                    f"{server_url}/retrieve_subgraph",
                    json={
                        "node_ids": node_ids[:10],
                        "radius": radius,
                        "max_nodes": max_nodes,
                        "max_edges": max_edges,
                    },
                    timeout=float(os.environ.get("SUBGRAPH_CLIENT_TIMEOUT", "180")),
                )
                resp.raise_for_status()
                data = resp.json()
                # Check success: the server returns success=False on timeout/error with empty
                # nodes/edges. Previously we returned that silently → KG edges vanished with no
                # log. Only accept a non-empty subgraph; otherwise fall through to the term path.
                if data.get("success") is not False and data.get("edges"):
                    return {
                        "entities": entities,
                        "subgraph": {"nodes": data.get("nodes", []), "edges": data.get("edges", [])},
                    }
                logger.warning(
                    f"Subgraph by node_ids unusable (success={data.get('success')}, "
                    f"n_edges={len(data.get('edges', []))}, error={data.get('error')}); node_ids={node_ids[:10]} -> falling back to terms"
                )
            except Exception as e:
                logger.warning(f"Subgraph by node_ids failed: {e}, falling back to terms")

    # Fallback: by terms
    try:
        resp = await http_client.post(
            f"{server_url}/retrieve_subgraph_by_terms",
            json={
                "terms": terms[:6],
                "radius": radius,
                "max_nodes": max_nodes,
                "max_edges": max_edges,
            },
            timeout=float(os.environ.get("SUBGRAPH_CLIENT_TIMEOUT", "180")),
        )
        resp.raise_for_status()
        data = resp.json()
        sg = data.get("subgraph", {}) or {}
        if data.get("success") is False or not sg.get("edges"):
            logger.warning(
                f"Subgraph by terms unusable (success={data.get('success')}, "
                f"n_edges={len(sg.get('edges', []))}, error={data.get('error')}); terms={terms[:6]}"
            )
        return {
            "entities": data.get("entities", []),
            "subgraph": sg,
        }
    except Exception as e:
        logger.warning(f"Subgraph retrieval failed: {e}")
        return {"entities": [], "subgraph": {}}


# ============================================================================
# FAERS Signal Data
# ============================================================================

async def _fetch_faers(drug: str, event: str = "", timeout: int = 15) -> Dict[str, Any]:
    """Query openFDA FAERS for signal data."""
    loop = asyncio.get_event_loop()

    def _query():
        names = _get_drug_search_names(drug)
        for name in names:
            enc_drug = urllib.parse.quote(name)
            search = f'patient.drug.openfda.generic_name:"{enc_drug}"'
            if event:
                enc_event = urllib.parse.quote(event)
                search += f'+AND+patient.reaction.reactionmeddrapt:"{enc_event}"'
            search = _faers_date_clause(search)
            url = f"https://api.fda.gov/drug/event.json?search={search}&count=patient.reaction.reactionmeddrapt.exact&limit=10"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PVigil"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read())
                    results = data.get("results", [])
                    if results:
                        return {"found": True, "drug": name, "event": event, "top_reactions": results[:10]}
            except Exception:
                continue
        return {"found": False, "drug": drug, "event": event}

    return await loop.run_in_executor(None, _query)


def _fetch_drug_class_safety(drug_name: str, timeout: int = 15) -> Dict[str, Any]:
    """Fetch pharmacological class and class members via RxNorm RxClass API.

    Flow: drug → RxNorm ATC classes → pick largest non-combination class → get members.
    Cached on disk (positive only) to avoid repeated API calls.
    """
    import time as _time

    cache_key = f"class_{drug_name.lower().strip()}"
    disk = _disk_cache_get("class", cache_key)
    if disk is not None and disk.get("found"):
        return disk

    # Normalize drug name (paracetamol → acetaminophen etc.)
    search_names = _get_drug_search_names(drug_name)

    for name in search_names:
        enc = urllib.parse.quote(name)

        # Step 1: Get ATC classes
        url = f"https://rxnav.nlm.nih.gov/REST/rxclass/class/byDrugName.json?drugName={enc}&relaSource=ATC"
        data = None
        try:
            with _EXT_API_SEM:
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read())
        except urllib.error.HTTPError as he:
            if 400 <= he.code < 500:
                continue
        except Exception:
            continue

        if data is None:
            continue

        entries = data.get("rxclassDrugInfoList", {}).get("rxclassDrugInfo", [])
        if not entries:
            continue

        # Collect unique classes, skip combinations
        candidates = {}
        for e in entries:
            cls = e.get("rxclassMinConceptItem", {})
            cid = cls.get("classId", "")
            cname = cls.get("className", "")
            if not cid or len(cid) < 4:
                continue
            if "combination" in cname.lower():
                continue
            if cid not in candidates:
                candidates[cid] = cname

        if not candidates:
            continue

        # Step 2: For each candidate, count members → pick largest class
        best = None
        best_count = 0
        for cid, cname in candidates.items():
            try:
                url2 = f"https://rxnav.nlm.nih.gov/REST/rxclass/classMembers.json?classId={cid}&relaSource=ATC"
                with _EXT_API_SEM:
                    with urllib.request.urlopen(url2, timeout=timeout) as resp:
                        data2 = json.loads(resp.read())
                members = data2.get("drugMemberGroup", {}).get("drugMember", [])
                n = len(members)
                if n > best_count:
                    best_count = n
                    member_names = list(set(
                        m.get("minConcept", {}).get("name", "")
                        for m in members
                        if m.get("minConcept", {}).get("name", "")
                    ))
                    member_names = [m for m in member_names if m.lower() != drug_name.lower() and m.lower() != name.lower()][:10]
                    best = {"id": cid, "name": cname, "members": member_names}
            except Exception:
                continue

        if best:
            result = {
                "found": True,
                "drug": drug_name,
                "class_id": best["id"],
                "class_name": best["name"],
                "class_members": best["members"],
            }
            _disk_cache_set("class", cache_key, result)
            return result

    return {"found": False, "drug": drug_name}


def _fetch_faers_sync(drug: str, event: str = "", timeout: int = 30) -> Dict[str, Any]:
    """Sync version of _fetch_faers for use in _retrieve_all_sync.

    Robustness (same pattern as fetch_drug_label):
      - Only trust positive disk cache (never return cached {"found": False}).
      - Concurrency-limited via _EXT_API_SEM.
      - Retry with exponential backoff on transient errors.
      - 4xx responses treated as permanent (no retry).
      - Never persist negative results to disk.
      - Also try brand_name in addition to generic_name.
      - Try event-less query as additional fallback when specific event has no hits.

    Beyond the historical "top reactions" output, this version also fetches
    three signals that PV reasoning actually relies on (each cached
    independently so repeat calls don't re-hit the API):
      - PRR / ROR (disproportionality)  → signal_detection / causality
      - Outcomes (death / hospitalised / etc.)  → seriousness_assessment
      - Top concomitant drugs  → causality (alt cause) / DDI / confounding
    """
    import time as _time
    faers_key = f"{drug.lower()}|{event.lower()}"
    disk = _disk_cache_get("faers", faers_key)
    if disk is not None and disk.get("found"):
        return disk

    # See fetch_drug_label for the rationale; we collect transient failures so
    # the dispatcher can show "service error" rather than "no signal".
    service_errors: List[str] = []

    def _faers_http(url: str):
        last_exc = None
        for attempt in range(3):  # 0, 1, 2 → 2 retries
            try:
                with _EXT_API_SEM:
                    req = urllib.request.Request(url, headers={"User-Agent": "PVigil"})
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        return json.loads(resp.read())
            except urllib.error.HTTPError as he:
                if 400 <= he.code < 500:
                    return None  # permanent miss, no retry
                last_exc = he
            except Exception as e:
                last_exc = e
            if attempt < 2:
                _time.sleep(1.0 * (2 ** attempt))
        if last_exc is not None:
            service_errors.append(f"{type(last_exc).__name__}: {last_exc}")
        return None

    def _faers_meta_total(extra_search: str = "") -> Optional[int]:
        """Use openFDA's `meta.results.total` to get a population count for a
        search clause. We pass `&limit=1` so the body is small; the total
        comes from meta.results.total. Returns None on failure.

        Cached separately by extra_search so PRR/ROR sub-queries are
        deduplicated across overlapping FAERS calls.
        """
        extra_search = _faers_date_clause(extra_search)
        sub_key = f"meta_total|{extra_search}"
        cached = _disk_cache_get("faers_sub", sub_key)
        if cached is not None and "value" in cached:
            return cached["value"]
        url = "https://api.fda.gov/drug/event.json?limit=1"
        if extra_search:
            url += f"&search={extra_search}"
        # With the date rule in force, even the population total N is taken
        # over the reports received before the case, so that PRR, ROR and IC
        # are computed on one population and not on two.
        data = _faers_http(url)
        if data is None:
            return None
        total = (data.get("meta") or {}).get("results", {}).get("total")
        if isinstance(total, int):
            _disk_cache_set("faers_sub", sub_key, {"value": total})
        return total if isinstance(total, int) else None

    def _faers_count(extra_search: str, count_field: str, limit: int = 10):
        """Run a `count=` aggregation under a `search=` clause. Returns the
        list of {term, count} buckets, or None on failure."""
        extra_search = _faers_date_clause(extra_search)
        sub_key = f"count|{count_field}|{extra_search}"
        cached = _disk_cache_get("faers_sub", sub_key)
        if cached is not None and "results" in cached:
            return cached["results"]
        url = (f"https://api.fda.gov/drug/event.json?search={extra_search}"
               f"&count={count_field}&limit={limit}")
        data = _faers_http(url)
        if data is None:
            return None
        results = data.get("results") or []
        _disk_cache_set("faers_sub", sub_key, {"results": results})
        return results

    def _faers_tto(extra_search: str, drug_search_name: str,
                   event_search_name: str, sample_size: int = 20) -> Optional[Dict]:
        """Fetch a sample of raw FAERS reports for the drug+event combo and
        compute time-to-onset (TTO) statistics from drugstartdate vs
        reaction-onset / receivedate.

        TTO is one of the 6 WHO-UMC causality criteria and a major RUCAM
        component; without it, causality / dili / pregnancy reasoning has no
        temporal anchor. We compute summary stats (median, IQR, N) so the
        output stays at ~30-40 tokens.
        """
        extra_search = _faers_date_clause(extra_search)
        sub_key = f"tto|{extra_search}"
        cached = _disk_cache_get("faers_sub", sub_key)
        if cached is not None and "median_days" in cached:
            return cached

        url = (f"https://api.fda.gov/drug/event.json?search={extra_search}"
               f"&limit={sample_size}")
        data = _faers_http(url)
        if data is None or not data.get("results"):
            return None

        def _parse_faers_date(s):
            """FAERS dates are typically 'YYYYMMDD' or 'YYYYMM' or 'YYYY'."""
            if not s or not isinstance(s, str):
                return None
            s = s.strip()
            try:
                if len(s) == 8:
                    from datetime import date
                    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
                if len(s) == 6:
                    from datetime import date
                    return date(int(s[:4]), int(s[4:6]), 15)  # mid-month
                if len(s) == 4:
                    from datetime import date
                    return date(int(s), 6, 15)  # mid-year
            except (ValueError, TypeError):
                return None
            return None

        drug_lower = drug_search_name.lower()
        ttos: List[int] = []  # days
        n_reports = 0
        n_with_tto = 0
        for report in data["results"][:sample_size]:
            n_reports += 1
            patient = report.get("patient") or {}
            drugs = patient.get("drug") or []
            # Find the suspect drug entry — match by openfda generic_name OR
            # medicinalproduct (case-insensitive substring match).
            suspect_start = None
            for d in drugs:
                generic = (((d.get("openfda") or {}).get("generic_name") or [""])[0]
                           or "").lower()
                medicinal = (d.get("medicinalproduct", "") or "").lower()
                if drug_lower in generic or drug_lower in medicinal:
                    suspect_start = _parse_faers_date(d.get("drugstartdate"))
                    if suspect_start:
                        break
            if not suspect_start:
                continue
            # Reaction date isn't a separate FAERS field for most reports;
            # use `receivedate` (when FDA received the report) or `receiptdate`
            # as a best-effort proxy. Both are ≥ reaction onset, so TTO is
            # an upper bound — useful but report it as such in the docstring.
            recv = _parse_faers_date(
                report.get("receivedate") or report.get("receiptdate")
            )
            if not recv:
                continue
            delta = (recv - suspect_start).days
            if 0 <= delta <= 365 * 5:  # filter implausible
                ttos.append(delta)
                n_with_tto += 1

        if not ttos:
            result = {"median_days": None, "p25": None, "p75": None,
                      "n_with_tto": 0, "n_sampled": n_reports}
        else:
            ttos_sorted = sorted(ttos)
            n = len(ttos_sorted)
            median = ttos_sorted[n // 2]
            p25 = ttos_sorted[max(n // 4, 0)]
            p75 = ttos_sorted[min((3 * n) // 4, n - 1)]
            result = {"median_days": median, "p25": p25, "p75": p75,
                      "n_with_tto": n_with_tto, "n_sampled": n_reports}
        _disk_cache_set("faers_sub", sub_key, result)
        return result

    names = _get_drug_search_names(drug)
    # Two passes: with event filter, then without (in case event term doesn't match MedDRA exactly)
    event_filters = [event, ""] if event else [""]
    for ev in event_filters:
        for name in names:
            for field in ("patient.drug.openfda.generic_name", "patient.drug.openfda.brand_name"):
                enc_drug = urllib.parse.quote(name)
                drug_clause = f'{field}:"{enc_drug}"'
                search = drug_clause
                if ev:
                    enc_event = urllib.parse.quote(ev)
                    search += f'+AND+patient.reaction.reactionmeddrapt:"{enc_event}"'
                url = (f"https://api.fda.gov/drug/event.json?search={search}"
                       f"&count=patient.reaction.reactionmeddrapt.exact&limit=10")
                data = _faers_http(url)
                if data is None:
                    continue
                results = data.get("results", [])
                if not results:
                    continue

                # ── Build the signal pack: disproportionality + outcomes + concomitants ──
                # Disproportionality only makes sense when we have a specific
                # event; for event-less queries we report just the descriptive
                # counts.
                signal: Dict[str, Any] = {}
                if ev:
                    enc_event = urllib.parse.quote(ev)
                    n_drug_event = _faers_meta_total(search) or 0
                    n_drug = _faers_meta_total(drug_clause) or 0
                    n_event = _faers_meta_total(
                        f'patient.reaction.reactionmeddrapt:"{enc_event}"'
                    ) or 0
                    n_total = _faers_meta_total("") or 0
                    a = n_drug_event
                    b = max(n_drug - a, 0)
                    c = max(n_event - a, 0)
                    d = max(n_total - n_drug - n_event + a, 0)
                    prr = ror = None
                    if a > 0 and b >= 0 and c > 0 and (a + b) > 0 and (c + d) > 0:
                        prr = (a / (a + b)) / (c / (c + d)) if (c / (c + d)) > 0 else None
                    if a > 0 and b > 0 and c > 0 and d > 0:
                        ror = (a * d) / (b * c)
                    # Heuristic positive signal: PRR ≥ 2 with at least 3 reports
                    # (de-facto MHRA / EVDAS thresholds for early signal).
                    signal_positive = (
                        prr is not None and prr >= 2.0 and a >= 3
                    )
                    signal["counts"] = {
                        "drug_event": a, "drug_total": n_drug,
                        "event_total": n_event, "all_total": n_total,
                    }
                    signal["prr"] = round(prr, 2) if prr is not None else None
                    signal["ror"] = round(ror, 2) if ror is not None else None
                    signal["signal_positive"] = signal_positive

                # Outcomes for drug+event reports (or drug-only if no event):
                # patient.reaction.reactionoutcome codes: 1=recovered, 2=recovering,
                # 3=not recovered, 4=recovered with sequelae, 5=fatal, 6=unknown.
                # We surface the seriousness aggregate first because that maps
                # directly to ICH E2A criteria used by the seriousness task.
                outcomes_search = search
                signal["seriousness"] = {
                    "death": _faers_count(outcomes_search, "seriousnessdeath.exact"),
                    "hospitalization": _faers_count(outcomes_search, "seriousnesshospitalization.exact"),
                    "life_threatening": _faers_count(outcomes_search, "seriousnesslifethreatening.exact"),
                    "disabling": _faers_count(outcomes_search, "seriousnessdisabling.exact"),
                }
                signal["reaction_outcome"] = _faers_count(
                    outcomes_search, "patient.reaction.reactionoutcome.exact",
                )

                # Concomitant drugs reported alongside the suspect drug+event.
                # Most-coreported other drugs help (a) propose alternative causes
                # for causality assessment, (b) flag DDI signals, (c) reveal the
                # underlying indication that may itself explain the AE.
                concomitants_raw = _faers_count(
                    outcomes_search, "patient.drug.openfda.generic_name.exact", limit=15,
                ) or []
                drug_lower = name.lower()
                concomitants = [
                    {"term": r.get("term"), "count": r.get("count")}
                    for r in concomitants_raw
                    if (r.get("term") or "").lower() != drug_lower
                ][:6]
                signal["concomitants"] = concomitants

                # Time-to-onset summary: the WHO-UMC "time relationship" criterion
                # and a major RUCAM component for DILI. Only meaningful when an
                # event was specified.
                if ev:
                    signal["tto"] = _faers_tto(outcomes_search, name, ev)

                hit = {
                    "found": True,
                    "drug": name,
                    "event": event,
                    "top_reactions": results[:10],
                    "source": "openFDA-FAERS",
                    "fallback_no_event": (ev == "" and event != ""),
                    "signal": signal,
                }
                _disk_cache_set("faers", faers_key, hit)
                return hit

    # All paths failed — return miss, but do NOT persist to disk (avoid cache poisoning).
    # If every upstream call hit a transient (5xx/timeout) error, attach errors so the
    # caller can render "FAERS service error" rather than "no adverse-event reports
    # found", which would otherwise teach the SFT student to ignore FAERS outages.
    miss = {"found": False, "drug": drug, "event": event}
    if service_errors:
        miss["errors"] = service_errors[:3]
    return miss


# ============================================================================
# MedDRA Lookup
# ============================================================================

_meddra_fn = None
# Tracks MedDRA index state across the process so all lookups know whether to
# return real data or an explicit "service unavailable" error. Without this,
# missing RRF files / unset MEDDRA_DIR silently turned every lookup into an
# indistinguishable "not found", which the SFT student would learn to treat
# as "no MedDRA term exists" — wrong, and unrecoverable from training data.
_meddra_status: Optional[str] = None  # None | "ok" | "missing" | "import_error"


def _get_meddra():
    global _meddra_fn, _meddra_status
    if _meddra_fn is not None:
        return _meddra_fn

    try:
        # Exact-match first with the LLT to PT lift. Falls back to the older module
        # when this one is absent — same
        # API, identical return schema, just slightly more permissive matching.
        from .query_meddra import meddra_lookup
    except ImportError as e:
        logger.error(
            "[MedDRA] Cannot import pvigil.tools.query_meddra (%s). All MedDRA "
            "lookups will return an explicit error so the agent can react "
            "instead of silently treating it as 'no data'.", e,
        )
        _meddra_status = "import_error"
        _err = f"MedDRA module import failed: {type(e).__name__}: {e}"
        _meddra_fn = lambda *a, **kw: {"found": False, "errors": [_err]}
        return _meddra_fn

    # Startup health check: 'headache' is a stable, common MedDRA PT. If the
    # index is loaded correctly the lookup returns found=True with a 'pt'
    # field; if the RRF files are missing/empty (deleted scratch space, or
    # MEDDRA_DIR not set), it returns found=False — at which point we mark
    # the whole tool as unavailable rather than letting every per-term call
    # silently 'not find' anything.
    try:
        probe = meddra_lookup("headache")
    except Exception as e:
        logger.error("[MedDRA] Probe lookup raised %s: %s", type(e).__name__, e)
        probe = None

    if isinstance(probe, dict) and probe.get("found") and probe.get("pt"):
        _meddra_status = "ok"
        logger.info(
            "[MedDRA] Sanity check passed (headache → PT='%s'). Index is loaded.",
            probe.get("pt"),
        )
        _meddra_fn = meddra_lookup
        return _meddra_fn

    _meddra_status = "missing"
    logger.error(
        "[MedDRA] Sanity check FAILED — probe 'headache' returned %r. RRF "
        "files are likely missing or MEDDRA_DIR is unset. All meddra lookups "
        "will now return an explicit service-error so the SFT trace correctly "
        "reflects that MedDRA was unavailable, not that no data exists.",
        probe,
    )
    _meddra_err = (
        "MedDRA index not loaded — check MEDDRA_DIR and that MRCONSO.RRF / "
        "MRHIER.RRF are present and readable."
    )
    _meddra_fn = lambda *a, **kw: {"found": False, "errors": [_meddra_err]}
    return _meddra_fn


# ============================================================================
# Evidence Pack Formatting
# ============================================================================

# Boilerplate section titles to filter out from clinical guidelines
_BOILERPLATE_PATTERNS = {
    "your responsibility", "update information", "marketing authoris",
    "regulatory information", "quality statement",
    "how the recommendations might affect", "putting this guideline into practice",
    "terms used in this guideline", "about this guideline",
    "how to use this guideline", "who developed this",
    "who is it for", "what is this guideline about", "audit support",
    "committee members", "committee discussion",
    "consideration of the evidence", "the committee discussed",
}


def _is_boilerplate_section(title: str) -> bool:
    """Check if a clinical guideline section title is boilerplate (no clinical value)."""
    t = title.lower().strip()
    return any(pat in t for pat in _BOILERPLATE_PATTERNS)


def _format_evidence_pack(
    guidelines: List[Dict],
    entities: List[Dict],
    subgraph: Dict,
    label_result: Optional[Dict],
    faers_result: Optional[Dict],
    meddra_result: Optional[Dict],
) -> Tuple[str, List[Dict], Dict]:
    """Format all evidence into display_text + items + evidence_graph.

    Returns (display_text, items, evidence_graph) where:
      - display_text: human-readable text for the model
      - items: flat list of evidence items with ref_ids
      - evidence_graph: {"nodes": [...], "edges": [...]} connecting all evidence

    The graph connects:
      guideline_node → has_section → section_node (ref_id G1, G2...)
      drug_node → has_label_section → label_section_node (ref_id L1, L2...)
      entity_node → [KG relations] → entity_node (ref_id K1, K2...)
      entity_node → mentioned_in → section_node
    """

    items = []
    display_parts = []
    idx = {"G": 0, "K": 0, "L": 0, "F": 0, "M": 0}

    # Graph output
    graph_nodes: List[Dict] = []
    graph_edges: List[Dict] = []
    ref_id_to_node_id: Dict[str, str] = {}  # Track ref_id → graph node_id for edges

    # ── Drug Label ──
    if label_result and label_result.get("found"):
        label_lines = []
        inn = label_result.get("inn", label_result.get("drug_name", ""))

        # Drug node
        drug_node_id = f"drug_{inn.lower().replace(' ', '_')}"
        graph_nodes.append({
            "id": drug_node_id, "type": "drug", "name": inn,
            "source": "drug_label",
        })

        for sec_name, sec_text in label_result.get("sections", {}).items():
            idx["L"] += 1
            ref_id = f"L{idx['L']}"
            header = sec_name.replace("_", " ").upper()
            # Sentence-boundary truncate so drug-interaction tables and
            # warnings sections don't get cut mid-row / mid-word. The
            # "[truncated]" suffix tells the model when a section is clipped
            # so it can decide whether to issue a follow-up retrieval.
            text = _truncate_at_sentence(sec_text, MAX_LABEL_TEXT)

            label_node_id = f"label_{ref_id}"
            graph_nodes.append({
                "id": label_node_id, "type": "label_section", "name": f"{inn} - {header}",
                "ref_id": ref_id, "text": text[:300],
            })
            graph_edges.append({
                "source": drug_node_id, "target": label_node_id,
                "relation": "has_label_section",
            })
            ref_id_to_node_id[ref_id] = label_node_id

            items.append({
                "ref_id": ref_id, "source": "drug_label",
                "title": f"{inn} - {header}", "drug": inn, "section": header, "text": text,
            })
            label_lines.append(f"[{ref_id}] (drug_label) {inn} | {header}\n{text}")

        if label_lines:
            display_parts.append(
                f"=== DRUG LABEL: {inn.upper()} ({label_result.get('source', '')}) ===\n"
                + "\n".join(label_lines)
            )

    # ── MedDRA ──
    if meddra_result and meddra_result.get("found"):
        idx["M"] += 1
        ref_id = f"M{idx['M']}"
        pt = meddra_result.get("pt", "")
        hier = meddra_result.get("hierarchy", {})
        soc = hier.get("SOC", meddra_result.get("soc", ""))
        hlt = hier.get("HLT", meddra_result.get("hlt", ""))
        hlgt = hier.get("HLGT", "")
        # If SOC/HLT didn't resolve to a readable name (query_meddra falls back to
        # raw CUI when the ancestor concept isn't a MedDRA PT), hide the CUI
        # rather than rendering "SOC: C0851742" to the model.
        def _clean(x: str) -> str:
            if not x: return ""
            s = str(x).strip()
            # UMLS CUI pattern: C + 7 digits
            if re.fullmatch(r"C\d{7}", s): return ""
            return s
        soc, hlt, hlgt = _clean(soc), _clean(hlt), _clean(hlgt)
        # MedDRA hierarchy goes out as structured keys (below); `text` is clean prose
        # (no pipes) so the reward NLI still reads the readable hierarchy.
        hier = ", ".join(f"{lbl} {v}" for lbl, v in (("SOC", soc), ("HLGT", hlgt), ("HLT", hlt)) if v)
        text = f"{pt}, {hier}" if hier else pt

        meddra_node_id = f"meddra_{ref_id}"
        graph_nodes.append({
            "id": meddra_node_id, "type": "meddra_term", "name": pt,
            "ref_id": ref_id, "soc": soc, "hlt": hlt,
        })
        ref_id_to_node_id[ref_id] = meddra_node_id

        items.append({"ref_id": ref_id, "source": "meddra", "title": pt,
                      "PT": pt, "HLT": hlt, "HLGT": hlgt, "SOC": soc, "text": text})
        display_parts.append(f"=== MEDDRA CODING ===\n[{ref_id}] (meddra) {text}")

    # ── FAERS Signal ──
    if faers_result and faers_result.get("found"):
        idx["F"] += 1
        ref_id = f"F{idx['F']}"
        top_rxns = faers_result.get("top_reactions", [])
        signal = faers_result.get("signal") or {}

        text_lines = [f"Drug: {faers_result['drug']}"]
        if faers_result.get("event"):
            text_lines[0] += f" | Event: {faers_result['event']}"

        # Disproportionality block — the actual PV signal-detection metric.
        # Only present when an event was specified (PRR/ROR require both axes).
        counts = signal.get("counts") or {}
        if counts:
            a = counts.get("drug_event", 0)
            n_drug = counts.get("drug_total", 0)
            pct = (100 * a / n_drug) if n_drug else 0
            text_lines.append(
                f"Reports: {a} drug+event of {n_drug} total drug reports "
                f"({pct:.1f}%)"
            )
            prr = signal.get("prr")
            ror = signal.get("ror")
            sig_flag = signal.get("signal_positive")
            if prr is not None or ror is not None:
                metrics = []
                if prr is not None:
                    metrics.append(f"PRR={prr}")
                if ror is not None:
                    metrics.append(f"ROR={ror}")
                tag = (" (signal positive: PRR≥2 with n≥3)"
                       if sig_flag else " (signal not positive)")
                text_lines.append(
                    "Disproportionality: " + ", ".join(metrics) + tag
                )

        # Time-to-onset — WHO-UMC time relationship + RUCAM (DILI) input.
        # Reported as median + IQR + N to keep it compact (~30-40 tokens).
        # NOTE: TTO uses `receivedate` as the upper bound when reaction-onset
        # is not present (most reports), so the values are upper-bound
        # estimates — flagged in the display so the model interprets them
        # accordingly.
        tto = signal.get("tto") or {}
        if tto.get("median_days") is not None:
            text_lines.append(
                "Time-to-onset (drug+event, FAERS receivedate – drugstartdate, "
                f"upper bound): median {tto['median_days']} days "
                f"(IQR {tto['p25']}–{tto['p75']}, n={tto['n_with_tto']} of "
                f"{tto['n_sampled']} sampled reports)"
            )

        # Seriousness aggregate — directly informs the seriousness_assessment
        # task and adds outcome context to causality reasoning. We extract the
        # "Yes" bucket count for each seriousness flag.
        seriousness = signal.get("seriousness") or {}
        def _sum_yes(buckets):
            if not buckets:
                return None
            for b in buckets:
                # openFDA encodes seriousness flags as "1" (Yes) or absent
                if str(b.get("term")) == "1":
                    return int(b.get("count", 0))
            return 0
        s_death = _sum_yes(seriousness.get("death"))
        s_hosp = _sum_yes(seriousness.get("hospitalization"))
        s_lt = _sum_yes(seriousness.get("life_threatening"))
        s_dis = _sum_yes(seriousness.get("disabling"))
        if any(v is not None for v in (s_death, s_hosp, s_lt, s_dis)):
            text_lines.append(
                "Seriousness (drug+event reports): "
                f"death={s_death or 0}, hospitalised={s_hosp or 0}, "
                f"life-threatening={s_lt or 0}, disabling={s_dis or 0}"
            )

        # Concomitant drugs — supports causality (alternative cause), DDI
        # detection, and confounding-by-indication analysis. Suspect drug
        # itself was already filtered out at fetch time.
        concomitants = signal.get("concomitants") or []
        if concomitants:
            text_lines.append(
                "Top concomitant drugs (drug+event reports): "
                + ", ".join(
                    f"{c['term']} (n={c['count']})" for c in concomitants[:5]
                )
            )

        # Top reactions (kept for compatibility / quick scan).
        if top_rxns:
            text_lines.append(
                "Top reported reactions: "
                + ", ".join(f"{r['term']} (n={r['count']})" for r in top_rxns[:5])
            )

        text = "\n".join(text_lines)

        faers_node_id = f"faers_{ref_id}"
        graph_nodes.append({
            "id": faers_node_id, "type": "faers_signal", "name": f"FAERS: {faers_result['drug']}",
            "ref_id": ref_id,
        })
        ref_id_to_node_id[ref_id] = faers_node_id

        items.append({"ref_id": ref_id, "source": "faers", "title": "FAERS Signal Data", "text": text})
        display_parts.append(f"=== FAERS SIGNAL DATA ===\n[{ref_id}] (faers) {text}")

    # ── Guidelines ──
    # Track guideline-level nodes (one per guideline, multiple sections underneath)
    seen_guideline_nodes: Dict[str, str] = {}  # guideline_id → graph_node_id

    if guidelines:
        guideline_lines = []
        for sec in guidelines:
            section_title = sec.get("title", sec.get("section_title", ""))

            # The boilerplate filter applies to PV documents too.
            # boilerplate was previously filtered only (TOC, references, copyright,
            # "consideration of the evidence", etc.) on CLINICAL guidelines,
            # because the original concern was clinical-section TOCs being
            # mistaken for content. But PV guidelines (CIOMS, ICH E2x, GVP)
            # also have TOC / glossary / scope / "background" sections that
            # carry no PV-actionable content and just consume the model's
            # top-K budget. Applying the same boilerplate set to PV gives
            # cleaner [G1] evidence without any change to citation tags.
            gl_type = sec.get("guideline_type", "")
            if _is_boilerplate_section(section_title):
                # Tag-only filter; the citation prefix [G1] etc. for the kept
                # sections is unchanged.
                continue
            # (gl_type retained for downstream metadata only)
            _ = gl_type

            idx["G"] += 1
            ref_id = f"G{idx['G']}"
            gl_name = sec.get("guideline_name", "")
            gl_id = sec.get("guideline_id", "")
            sec_id = sec.get("section_id", "")
            org = sec.get("organization", "")
            # The server has always returned year; it was never put on the item, so
            # the model could not tell how current a guideline was. The year is
            # shown, never filtered on: a min_year cut would remove foundational
            # standards such as ICH E2A (1994).
            gl_year = str(sec.get("year", "") or "").strip()
            section_path = sec.get("section_path", "")
            pdf_url = sec.get("pdf_url", "")   # server returns it; carried as item provenance

            # Guideline evidence is easily delivered as fragments, from two causes:
            # a hard character cut made mid-word with no marker, and key-sentence
            # extraction replacing the section body outright, which breaks apart
            # the criteria tables. The default
            # behaviour is unchanged; each env var addresses one cause so they
            # can be A/B tested separately.
            _gl_cap = MAX_SECTION_TEXT
            try:
                _gl_cap = max(_gl_cap, int(os.environ.get("PVIGIL_GL_TEXT_CHARS", "0") or 0))
            except Exception:
                pass
            _gl_body = sec.get("text", "") or ""
            key_sents = sec.get("key_sentences", [])
            if _gl_cap > MAX_SECTION_TEXT:
                # Raising the cap also fixes how the cut is made: at a sentence
                # boundary, and marked so the model knows it was truncated.
                text = _truncate_at_sentence(_gl_body, _gl_cap)
            else:
                text = _gl_body[:_gl_cap]
            if key_sents:
                _ks = " ".join(key_sents)
                if os.environ.get("PVIGIL_GL_KEEP_BODY", "") == "1":
                    # Body first; key sentences become a supplement rather than a
                    # replacement.
                    if _ks and _ks not in text:
                        _room = _gl_cap - len(text)
                        if _room > 120:
                            text = text + "\n[key sentences] " + _ks[:_room - 18]
                else:
                    text = (_truncate_at_sentence(_ks, _gl_cap)
                            if _gl_cap > MAX_SECTION_TEXT else _ks[:_gl_cap])

            triplet = ""
            if gl_name and section_title:
                triplet = f"{gl_name} > {section_title}"
            elif gl_name:
                triplet = gl_name
            elif section_title:
                triplet = section_title
            if org:
                triplet = f"[{org}] {triplet}"

            # Add guideline-level node (once per guideline)
            if gl_id and gl_id not in seen_guideline_nodes:
                gl_node_id = f"gl_{gl_id}"
                graph_nodes.append({
                    "id": gl_node_id, "type": "guideline", "name": gl_name or gl_id,
                    "organization": org, "guideline_type": gl_type,
                })
                seen_guideline_nodes[gl_id] = gl_node_id

            # Add section node
            sec_node_id = f"sec_{ref_id}"
            graph_nodes.append({
                "id": sec_node_id, "type": "guideline_section",
                "name": section_title, "ref_id": ref_id,
                "section_path": section_path, "text": text[:300],
            })
            ref_id_to_node_id[ref_id] = sec_node_id

            # Edge: guideline → has_section → section
            if gl_id in seen_guideline_nodes:
                graph_edges.append({
                    "source": seen_guideline_nodes[gl_id], "target": sec_node_id,
                    "relation": "has_section",
                })

            # Render sibling-guideline sections as
            # `[Gi] (guideline, sibling) ...`. Frontend grammar is
            # unchanged — the parens content still starts with "guideline"
            # so the reward / evidence parser keeps treating it as a
            # guideline citation. Server-side flag is `is_sibling`.
            is_sib = bool(sec.get("is_sibling", False))
            tag = "guideline, sibling" if is_sib else "guideline"

            items.append({
                "ref_id": ref_id, "source": "guideline",
                "title": section_title, "guideline_name": gl_name,
                "guideline_id": gl_id, "section_id": sec_id,
                "organization": org, "guideline_type": gl_type,
                "section_path": section_path, "triplet": triplet, "text": text,
                "pdf_url": pdf_url, "year": gl_year,
                "is_sibling": is_sib,
            })
            guideline_lines.append(f"[{ref_id}] ({tag}) {triplet}\n{text}")

        if guideline_lines:
            display_parts.append("=== GUIDELINES ===\n" + "\n\n".join(guideline_lines))

    # ── Knowledge Graph Entities + Subgraph (with edge rendering) ──
    # Extract edges first so we can render them alongside entities.
    sg = subgraph if isinstance(subgraph, dict) else {}
    sg_inner = sg.get("subgraph", sg)
    sg_edges = sg_inner.get("edges", [])
    sg_nodes = sg_inner.get("nodes", [])

    # Build node_id → display_name lookup from subgraph nodes
    _sg_node_names: Dict[str, str] = {}
    for n in sg_nodes:
        nid = n.get("id", n.get("node_id", ""))
        nname = n.get("node_name", n.get("title", n.get("name", nid)))
        if nid:
            _sg_node_names[nid] = str(nname)

    kg_entities = entities or (subgraph.get("entities", []) if isinstance(subgraph, dict) else [])
    # node_ids of the QUERY-matched entities ([K] nodes). Used below to keep
    # graph_edges relevant (only edges touching a query entity), instead of
    # dumping the whole subgraph incl. unrelated hub-node edges.
    _entity_node_ids: set = set()
    if kg_entities:
        kg_lines = []
        for ent in kg_entities:
            if idx["K"] >= 10:
                break
            idx["K"] += 1
            ref_id = f"K{idx['K']}"
            node_name = ent.get("node_name", ent.get("name", ""))
            etype = ent.get("entity_type", "")
            node_id = ent.get("node_id", ent.get("entity_id", ""))
            if node_id:
                _entity_node_ids.add(node_id)

            kg_node_id = f"kg_{ref_id}"
            graph_nodes.append({
                "id": kg_node_id, "type": f"kg_{etype}", "name": node_name,
                "ref_id": ref_id, "node_id": node_id, "entity_type": etype,
            })
            ref_id_to_node_id[ref_id] = kg_node_id

            # ── Collect edges connected to this entity ──
            # Show outgoing AND incoming edges so the model sees the full
            # relationship context (e.g., "IBUPROFEN → has_adverse_effect →
            # Gastrointestinal hemorrhage", "IBUPROFEN → treats → Pain").
            edge_lines = []
            _MAX_EDGES_PER_ENTITY = 15  # cap to avoid prompt bloat
            for edge in sg_edges:
                src = edge.get("source", edge.get("from", ""))
                tgt = edge.get("target", edge.get("to", ""))
                rel = edge.get("relation", edge.get("type", ""))
                if not rel:
                    continue
                # verbalize the triple into a clinical sentence (NLI-readable
                # + model-friendly) instead of the cryptic `→ rel → tgt` arrow form.
                _verb = ""
                if src == node_id:
                    tgt_name = _sg_node_names.get(tgt) or _id2name(tgt) or tgt
                    _verb = _verbalize_kg_edge(node_name, rel, tgt_name)
                elif tgt == node_id:
                    src_name = _sg_node_names.get(src) or _id2name(src) or src
                    _verb = _verbalize_kg_edge(src_name, rel, node_name)
                if _verb:  # "" => opaque endpoint (ChEMBL/dev code), skip the edge
                    edge_lines.append("  - " + _verb)
                if len(edge_lines) >= _MAX_EDGES_PER_ENTITY:
                    break

            # Build rich text with entity + edges
            edge_text = "\n".join(edge_lines) if edge_lines else ""
            full_text = f"{etype}: {node_name}"
            if edge_text:
                full_text += "\n" + edge_text

            items.append({
                "ref_id": ref_id, "source": "kg",
                "title": node_name, "entity_type": etype, "text": full_text,
                "node_id": node_id, "node_name": node_name,
            })

            # Display line for the model prompt
            entity_line = f"[{ref_id}] (kg) {etype}: {node_name}"
            if edge_lines:
                entity_line += "\n" + "\n".join(edge_lines)
            kg_lines.append(entity_line)

        if kg_lines:
            display_parts.append("=== KNOWLEDGE GRAPH ===\n" + "\n".join(kg_lines))

    # ── Store edges in evidence_graph (for downstream metadata consumers) ──
    # Resolve endpoint IDs (CHEMBL.../HP_.../ENSG...) to human-readable names via
    # _sg_node_names (covers all subgraph nodes incl. neighbors) so [K-edge] reads
    # "CETIRIZINE --[contraindication]--> Eye abnormality" not raw ontology IDs.
    for edge in sg_edges:
        s = edge.get("source", edge.get("from", ""))
        t = edge.get("target", edge.get("to", ""))
        # Relevance filter: keep only edges DIRECTLY touching a query-matched
        # entity ([K] node). Without this, graph_edges dumped the ENTIRE subgraph
        # incl. hub-node edges unrelated to the query (e.g. a warfarin query
        # surfaced REPROTEROL's 100 interactions), which then dominated the
        # [K-edge] cap. Mirrors the per-entity edge text (src/tgt == node_id).
        if _entity_node_ids and not (s in _entity_node_ids or t in _entity_node_ids):
            continue
        graph_edges.append({
            "source": s,
            "target": t,
            "relation": edge.get("relation", edge.get("type", "")),
            "source_name": _sg_node_names.get(s) or _id2name(s) or s,
            "target_name": _sg_node_names.get(t) or _id2name(t) or t,
        })

    # ── Cross-source edges: link drug/entity nodes to guideline sections that mention them ──
    # Connect drug label node to KG drug entity if both exist
    for item in items:
        if item["source"] == "drug_label":
            drug_title = item.get("title", "").split(" - ")[0].lower()
            for kg_item in items:
                if kg_item["source"] == "kg" and drug_title in kg_item.get("node_name", "").lower():
                    src = ref_id_to_node_id.get(item["ref_id"])
                    tgt = ref_id_to_node_id.get(kg_item["ref_id"])
                    if src and tgt:
                        graph_edges.append({
                            "source": src, "target": tgt,
                            "relation": "same_drug",
                        })
                    break

    # ── Build display text ──
    # When we have content, show it. When empty, distinguish three cases so the
    # SFT agent learns the right reaction:
    #   1. transient service errors (retry / try another tool)
    #   2. genuine no-match (reformulate query / address a different factor)
    #   3. nothing was queried (shouldn't happen — but defensive)
    if display_parts:
        display_text = "\n\n".join(display_parts)
    else:
        service_error_msgs = []
        queried_sources = []
        for src_name, src_result in (
            ("drug_label", label_result),
            ("faers", faers_result),
            ("meddra", meddra_result),
        ):
            if src_result is None:
                continue
            queried_sources.append(src_name)
            errs = src_result.get("errors") if isinstance(src_result, dict) else None
            if errs:
                # Surface the FIRST error per source — keeps banner short.
                service_error_msgs.append(f"{src_name}: {errs[0]}")
        if guidelines is not None:
            queried_sources.append("guideline")
        if entities is not None or subgraph:
            queried_sources.append("kg")

        if service_error_msgs:
            display_text = (
                "(Service error — transient upstream failures: "
                + "; ".join(service_error_msgs)
                + ". This is NOT 'no data' — retry, or call a different tool.)"
            )
        elif queried_sources:
            display_text = (
                f"(No matching evidence found in queried sources: "
                f"{', '.join(queried_sources)}. Reformulate the query, or address "
                f"a different PV factor with a different tool.)"
            )
        else:
            display_text = "(No evidence found.)"
    if len(display_text) > MAX_DISPLAY_TEXT:
        display_text = display_text[:MAX_DISPLAY_TEXT] + "\n... [truncated]"

    evidence_graph = {"nodes": graph_nodes, "edges": graph_edges}

    return display_text, items, evidence_graph


def _build_structured_evidence(
    items: List[Dict],
    graph: Dict,
    *,
    task_type: Optional[str] = None,
    tool_name: str = "",
    tool_args: Optional[Dict] = None,
) -> Dict[str, Any]:
    """Normalize retrieval output for reward/evaluation.

    The model-visible text remains unchanged. This object is for downstream
    checks: citation faithfulness, uncited-source mention penalties, graph
    alignment, and audit/debug dashboards.
    """
    graph = graph if isinstance(graph, dict) else {"nodes": [], "edges": []}
    nodes = graph.get("nodes", []) or []
    edges = graph.get("edges", []) or []

    node_by_id: Dict[str, Dict] = {}
    ref_to_node_ids: Dict[str, List[str]] = {}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("id") or node.get("node_id") or "")
        if node_id:
            node_by_id[node_id] = node
        ref_id = str(node.get("ref_id") or "")
        if ref_id and node_id:
            ref_to_node_ids.setdefault(ref_id, []).append(node_id)

    normalized_edges: List[Dict[str, Any]] = []
    edges_by_node: Dict[str, List[Dict[str, Any]]] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("source") or edge.get("from") or "")
        tgt = str(edge.get("target") or edge.get("to") or "")
        rel = str(edge.get("relation") or edge.get("type") or "")
        if not (src and tgt):
            continue
        row = {
            "source": src,
            "target": tgt,
            "relation": rel,
            "source_name": edge.get("source_name") or node_by_id.get(src, {}).get("name", ""),
            "target_name": edge.get("target_name") or node_by_id.get(tgt, {}).get("name", ""),
        }
        normalized_edges.append(row)
        edges_by_node.setdefault(src, []).append(row)
        edges_by_node.setdefault(tgt, []).append(row)

    structured_items: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = {}
    for idx, item in enumerate(items or []):
        if not isinstance(item, dict):
            continue
        ref_id = str(item.get("ref_id") or "")
        source = str(item.get("source") or "")
        if source:
            source_counts[source] = source_counts.get(source, 0) + 1

        graph_node_ids = list(ref_to_node_ids.get(ref_id, []))
        explicit_node = str(item.get("node_id") or "")
        if explicit_node and explicit_node not in graph_node_ids:
            graph_node_ids.append(explicit_node)

        adjacent_edges: List[Dict[str, Any]] = []
        for node_id in graph_node_ids:
            adjacent_edges.extend(edges_by_node.get(node_id, []))
        seen_edge_keys = set()
        dedup_edges: List[Dict[str, Any]] = []
        for edge in adjacent_edges:
            key = (edge.get("source"), edge.get("target"), edge.get("relation"))
            if key in seen_edge_keys:
                continue
            seen_edge_keys.add(key)
            dedup_edges.append(edge)

        text = str(item.get("text") or "")
        if source == "kg":  # verbalize any server-rendered arrow triples + drop opaque
            text = _normalize_kg_text(text)
        structured_items.append({
            "ref_id": ref_id,
            "local_ref_id": item.get("local_ref_id", ""),
            "source": source,
            "title": item.get("title", ""),
            "text": text,
            "text_preview": text[:500],
            "organization": item.get("organization", ""),
            "guideline_name": item.get("guideline_name", ""),
            "guideline_id": item.get("guideline_id", ""),
            "guideline_type": item.get("guideline_type", ""),
            "section_id": item.get("section_id", ""),
            "section_path": item.get("section_path", ""),
            "triplet": item.get("triplet", ""),
            "node_id": item.get("node_id", ""),
            "node_name": item.get("node_name", ""),
            "entity_type": item.get("entity_type", ""),
            "rank": idx + 1,
            "graph_node_ids": graph_node_ids,
            "adjacent_edges": dedup_edges[:20],
        })

    ref_index = {it["ref_id"]: it for it in structured_items if it.get("ref_id")}
    return {
        "schema_version": "pvatlas_evidence_v1",
        "tool_version": "pvigil.tools.query_actions",
        "tool_name": tool_name,
        "tool_args": tool_args or {},
        "task_type": task_type,
        "items": structured_items,
        "ref_index": ref_index,
        "source_counts": source_counts,
        "graph": {
            "nodes": nodes,
            "edges": normalized_edges,
        },
        "metadata": {
            "num_items": len(structured_items),
            "num_nodes": len(nodes),
            "num_edges": len(normalized_edges),
        },
    }


def _slug_ref_part(value: Any, max_len: int = 40) -> str:
    raw = str(value or "").strip().lower()
    raw = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    raw = re.sub(r"_+", "_", raw)
    return raw[:max_len].strip("_")


def _stable_ref_id(item: Dict[str, Any]) -> str:
    """Create a stable, citation-safe ref_id from real source metadata."""
    source = str(item.get("source") or "").lower()
    prefix = {
        "guideline": "G",
        "drug_label": "L",
        "kg": "K",
        "faers": "F",
        "meddra": "M",
    }.get(source, (str(item.get("ref_id") or "E")[:1].upper() or "E"))

    if source == "guideline":
        basis = "|".join(str(item.get(k, "")) for k in (
            "organization", "guideline_id", "guideline_name", "section_id",
            "section_path", "title",
        ))
        human = (
            _slug_ref_part(item.get("organization"), 10)
            or _slug_ref_part(item.get("guideline_name"), 16)
            or "guideline"
        )
        section = _slug_ref_part(item.get("section_id") or item.get("section_path") or item.get("title"), 30)
        stem = "_".join(p for p in (human, section) if p)
    elif source == "drug_label":
        basis = "|".join(str(item.get(k, "")) for k in ("title", "section", "text"))
        stem = _slug_ref_part(item.get("title") or "drug_label", 44)
    elif source == "kg":
        basis = "|".join(str(item.get(k, "")) for k in ("node_id", "node_name", "entity_type", "title", "text"))
        stem = _slug_ref_part(item.get("node_id") or item.get("node_name") or item.get("title") or "kg", 44)
    elif source == "faers":
        basis = "|".join(str(item.get(k, "")) for k in ("title", "text"))
        stem = _slug_ref_part(item.get("title") or "faers", 44)
    elif source == "meddra":
        basis = "|".join(str(item.get(k, "")) for k in ("title", "text", "soc", "hlt"))
        stem = _slug_ref_part(item.get("title") or "meddra", 44)
    else:
        basis = json.dumps(item, sort_keys=True, default=str)
        stem = _slug_ref_part(item.get("title") or item.get("ref_id") or source or "evidence", 44)

    digest = hashlib.sha1(basis.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{prefix}_{stem or 'evidence'}_{digest}"


def _apply_real_ref_ids(display_text: str, items: List[Dict], graph: Dict) -> Tuple[str, List[Dict], Dict]:
    """Replace local per-call refs with stable source-derived refs."""
    ref_map: Dict[str, str] = {}
    updated_items: List[Dict] = []
    used: set[str] = set()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        old_ref = str(item.get("ref_id") or "")
        new_item = dict(item)
        new_ref = _stable_ref_id(new_item)
        if new_ref in used:
            salt = hashlib.sha1((new_ref + old_ref).encode()).hexdigest()[:6]
            new_ref = f"{new_ref}_{salt}"
        used.add(new_ref)
        if old_ref:
            ref_map[old_ref] = new_ref
            new_item["local_ref_id"] = old_ref
        new_item["ref_id"] = new_ref
        updated_items.append(new_item)

    updated_display = display_text or ""
    for old_ref, new_ref in sorted(ref_map.items(), key=lambda kv: len(kv[0]), reverse=True):
        updated_display = updated_display.replace(f"[{old_ref}]", f"[{new_ref}]")
        updated_display = updated_display.replace(f'ref_id="{old_ref}"', f'ref_id="{new_ref}"')
        updated_display = updated_display.replace(f"ref_id='{old_ref}'", f"ref_id='{new_ref}'")

    updated_graph = dict(graph or {})
    updated_nodes = []
    for node in (updated_graph.get("nodes", []) or []):
        if not isinstance(node, dict):
            continue
        n2 = dict(node)
        old_ref = str(n2.get("ref_id") or "")
        if old_ref in ref_map:
            n2["local_ref_id"] = old_ref
            n2["ref_id"] = ref_map[old_ref]
        updated_nodes.append(n2)
    updated_graph["nodes"] = updated_nodes
    return updated_display, updated_items, updated_graph


def _tool_result(
    display_text: str,
    items: List[Dict],
    graph: Dict,
    *,
    task_type: Optional[str] = None,
    tool_name: str = "",
    tool_args: Optional[Dict] = None,
) -> Dict[str, Any]:
    display_text, items, graph = _apply_real_ref_ids(display_text, items, graph)
    # Verbalize any server-rendered KG arrow triples ("drug: X\n → rel → Y") into prose
    # + drop opaque-id edges, IN PLACE, so BOTH evidence_pack["items"] (what the agent
    # feeds the model + reward) and structured_evidence get clean text. This is the one
    # chokepoint every retrieve path funnels through. Idempotent (prose has no arrows).
    for _it in items:
        if isinstance(_it, dict) and _it.get("source") == "kg" and _it.get("text"):
            _it["text"] = _normalize_kg_text(str(_it["text"]))
    structured = _build_structured_evidence(
        items,
        graph,
        task_type=task_type,
        tool_name=tool_name,
        tool_args=tool_args,
    )
    return {
        "display_text": display_text,
        "items": items,
        # Keep evidence_graph inside evidence_pack because the rollout loop renders
        # response_data["evidence_pack"], not the top-level object.
        "evidence_pack": {
            "items": items,
            "evidence_graph": graph,
            "structured_evidence": structured,
        },
        "evidence_graph": graph,
        "structured_evidence": structured,
        "task_type": task_type,
    }


# ============================================================================
# Main Retrieval Orchestrator
# ============================================================================

async def retrieve_records(
    http_client,
    server_url: str,
    question: str,
    terms: List[str],
    tool_name: str = "query_actions",
    tool_args: Optional[Dict] = None,
    region: str = "GLOBAL",
    top_k_guideline: int = 8,
    max_subgraph_nodes: int = 30,
    include_drug_label: Optional[bool] = None,
    include_faers: Optional[bool] = None,
    include_meddra: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Main entry point for retrieval. Orchestrates all evidence sources
    with task-aware routing and two-stage guideline search.

    Returns dict with 'display_text', 'items', 'evidence_pack'.
    """
    tool_args = tool_args or {}
    # A task_type the model stated explicitly wins over the detector. The
    # built-in detector returns only eight short names, while the rule table is
    # keyed by the long activity names, so a detector result matched for 2 of the
    # 21 activities and silently missed the rest. Only an explicit long name
    # reaches _lookup_rule_sections.
    task_type = (tool_args.get("task_type") or "").strip() or None
    if not task_type:
        task_type = detect_task_type(question, tool_args.get("query", ""))

    # ── Determine what to fetch ──
    need_label = include_drug_label
    need_faers = include_faers
    need_meddra = include_meddra

    if need_label is None:
        need_label = task_type in ("expectedness", "causality", "dili",
                                   "confounding", "drug_interaction",
                                   "pregnancy", "pediatric", None)
    if need_faers is None:
        need_faers = task_type in ("signal",)
    if need_meddra is None:
        need_meddra = task_type in ("meddra",)

    # ── Extract drug and event from terms ──
    drugs = tool_args.get("drugs", [])
    events = tool_args.get("adverse_events", [])
    if not drugs and terms:
        drugs = terms[:2]
    if not events and len(terms) > 2:
        events = terms[2:4]

    # ── Route by tool_name ──
    guideline_query = question[:500]
    if tool_name == "retrieve_drug_label":
        drug = tool_args.get("drug", drugs[0] if drugs else "")
        section = tool_args.get("section", "adverse_reactions")
        label = fetch_drug_label(drug, _ext_with_boxed([section])) if drug else None
        display, items, graph = _format_evidence_pack([], [], {}, label, None, None)
        return _tool_result(display, items, graph, task_type=task_type, tool_name=tool_name, tool_args=tool_args)

    elif tool_name == "retrieve_guideline":
        guideline_query = tool_args.get("query", question[:500])

    elif tool_name == "retrieve_kg":
        entity = tool_args.get("entity", "")
        if entity:
            terms = [entity] + [t for t in terms if t != entity]

    elif tool_name == "retrieve_faers":
        need_faers = True
        drug = tool_args.get("drug", drugs[0] if drugs else "")
        event = tool_args.get("event", events[0] if events else "")
        faers = await _fetch_faers(drug, event)
        display, items, graph = _format_evidence_pack([], [], {}, None, faers, None)
        return _tool_result(display, items, graph, task_type=task_type, tool_name=tool_name, tool_args=tool_args)

    elif tool_name == "retrieve_meddra":
        need_meddra = True
        term = tool_args.get("term", "")
        meddra_fn = _get_meddra()
        meddra = meddra_fn(term) if term else {"found": False}
        display, items, graph = _format_evidence_pack([], [], {}, None, None, meddra)
        return _tool_result(display, items, graph, task_type=task_type, tool_name=tool_name, tool_args=tool_args)

    # ── Phase 1: Parallel fetch independent sources ──
    phase1_tasks = {}

    # Guidelines (two-stage)
    phase1_tasks["guidelines"] = _retrieve_guidelines_two_stage(
        http_client, server_url,
        query=guideline_query,
        question=question,
        top_k=int(tool_args.get("top_k") or tool_args.get("top_n") or top_k_guideline),
        region=region,
        task_type=task_type,
        # These two were previously unavailable, which made the filter a no-op.
        scope=tool_args.get("scope"),
        organization=tool_args.get("organization"),
    )

    # Entity resolution (needed before subgraph)
    if terms:
        phase1_tasks["entities"] = _resolve_entities(http_client, server_url, terms)

    # Drug label (direct API, no server dependency)
    if need_label and drugs:
        loop = asyncio.get_event_loop()
        phase1_tasks["label"] = loop.run_in_executor(
            None, lambda: fetch_drug_label(drugs[0], _ext_with_boxed(["adverse_reactions", "drug_interactions"]))
        )

    # FAERS
    if need_faers and drugs:
        event = events[0] if events else ""
        phase1_tasks["faers"] = _fetch_faers(drugs[0], event)

    # MedDRA
    if need_meddra and events:
        meddra_fn = _get_meddra()
        loop = asyncio.get_event_loop()
        phase1_tasks["meddra"] = loop.run_in_executor(None, lambda: meddra_fn(events[0]))

    # Await phase 1
    results = {}
    for key, coro in phase1_tasks.items():
        try:
            results[key] = await coro
        except Exception as e:
            logger.warning(f"Failed to fetch {key}: {e}")
            results[key] = None

    # ── Phase 2: Subgraph (depends on resolved entities from phase 1) ──
    resolved_entities = results.get("entities", [])
    if terms or resolved_entities:
        try:
            results["subgraph"] = await _retrieve_subgraph(
                http_client, server_url, terms,
                entities=resolved_entities if resolved_entities else None,
                max_nodes=max_subgraph_nodes,
            )
        except Exception as e:
            logger.warning(f"Subgraph failed: {e}")
            results["subgraph"] = {}

    # ── Post-process: filter clinical guideline sections to safety-relevant only ──
    guidelines = results.get("guidelines", [])
    if guidelines and task_type is not None:
        _SAFETY_TITLE_KW = {"adverse", "toxicity", "safety", "side effect", "contraindic",
                            "drug interaction", "hepatotoxic", "nephrotoxic", "cardiotoxic",
                            "monitoring", "dose modification", "dose reduction", "warning"}
        filtered = []
        for sec in guidelines:
            gl_type = sec.get("guideline_type", "")
            # PV guideline sections → always keep
            if gl_type in ("pv", "regulatory_pharmacovigilance_guideline", "pharmacovigilance_policy_guideline"):
                filtered.append(sec)
                continue
            # Clinical guideline sections → only keep safety-relevant ones
            title_lower = (sec.get("title", "") or "").lower()
            if any(kw in title_lower for kw in _SAFETY_TITLE_KW):
                filtered.append(sec)
                continue
            # Also keep if text mentions the specific drug/event from the question
            text_lower = (sec.get("text", "") or "")[:500].lower()
            if any(t.lower() in text_lower for t in terms[:3] if len(t) >= 4):
                filtered.append(sec)
        # Only apply filter if it doesn't remove everything
        if filtered:
            results["guidelines"] = filtered

    # ── DDI hub-noise cleanup ─────────────────────────────────────
    # For a drug-PAIR query the raw subgraph dumps BOTH drugs' entire interaction
    # neighborhoods (e.g. amiodarone↔{golimumab, entrectinib, ...} — hub noise
    # unrelated to the queried pair). Restrict edges to those connecting the two
    # queried drugs before rendering; the DDI PATH section above supplies the
    # authoritative pair evidence, so the pair-only subgraph just removes noise.
    _pd = str(tool_args.get("drug") or tool_args.get("entity") or "").strip().lower()
    _pc = str(tool_args.get("concomitant_drug") or "").strip().lower()
    if _pd and _pc:
        _sgw = results.get("subgraph") or {}
        _inner = _sgw.get("subgraph") if isinstance(_sgw, dict) else None
        if isinstance(_inner, dict) and _inner.get("edges"):
            _nm = {n.get("id"): str(n.get("node_name") or n.get("title") or "").lower()
                   for n in (_inner.get("nodes") or [])}

            def _keep_pair(e):
                _sk = e.get("source", e.get("from", ""))
                _tk = e.get("target", e.get("to", ""))
                s = _nm.get(_sk) or _id2name(_sk) or ""
                t = _nm.get(_tk) or _id2name(_tk) or ""
                return ((_pd in s) or (_pd in t)) and ((_pc in s) or (_pc in t))

            _kept = [e for e in _inner["edges"] if _keep_pair(e)]
            logger.info("[retrieve_kg] DDI subgraph pair-filter: %d→%d edges",
                        len(_inner["edges"]), len(_kept))
            _inner["edges"] = _kept
            _sgw["subgraph"] = _inner
            results["subgraph"] = _sgw

    # ── Format ──
    display_text, items, graph = _format_evidence_pack(
        guidelines=results.get("guidelines", []),
        entities=resolved_entities or [],
        subgraph=results.get("subgraph", {}),
        label_result=results.get("label"),
        faers_result=results.get("faers"),
        meddra_result=results.get("meddra"),
    )

    # ── DDI PATH evidence ──────────────────────────────────────────
    # For a drug-PAIR interaction query, the local subgraph pair-filter is
    # unreliable (entity resolution / 1-hop cap can miss a direct edge that
    # exists, and then dump hub noise). So for every pair we ALWAYS ask the server
    # for the shortest PAIR-SPECIFIC path via /retrieve_path_between, which
    # resolves both drugs and returns exactly the edge(s) connecting them — a
    # DIRECT interaction edge if one exists, else a mechanistic path (shared
    # enzyme/target/transporter). Verbalized into a [K] line so the model gets the
    # RIGHT pair fact instead of nothing or hub noise. Never raises.
    # The async path doesn't run the sync DDI branch, so compute the pair straight
    # from the tool args — a `concomitant_drug` is only ever passed by
    # search_drug_interactions, so its presence marks a drug-pair query.
    _ddi_drug = str(tool_args.get("drug") or tool_args.get("entity") or "").strip().lower()
    _ddi_conc = str(tool_args.get("concomitant_drug") or "").strip().lower()
    _ddi_pair = [_ddi_drug, _ddi_conc] if (_ddi_drug and _ddi_conc) else tool_args.get("_ddi_pair_filter")
    if _ddi_pair and len(_ddi_pair) >= 2 and _ddi_pair[0] and _ddi_pair[1]:
        try:
            _pr = await http_client.post(
                f"{server_url}/retrieve_path_between",
                json={"terms_a": [_ddi_pair[0]], "terms_b": [_ddi_pair[1]],
                      "max_hops": 2, "k": 3},
                timeout=60.0,
            )
            _paths = (_pr.json() or {}).get("paths") or []
        except Exception as _e:  # noqa: BLE001
            logger.warning("DDI path query failed: %s", str(_e)[:120])
            _paths = []
        _lines = []
        _is_direct = False
        for _p in _paths[:3]:
            _nm = _p.get("names") or []
            _rl = _p.get("rels") or []
            if len(_nm) < 2:
                continue
            if len(_rl) == 1 and any(k in _rl[0].lower() for k in ("interact", "synerg", "antagonist")):
                # Direct 1-hop edge — direction is drug->drug, verbalize faithfully.
                _is_direct = True
                _v = _verbalize_kg_edge(_nm[0], _rl[0], _nm[-1], drop_opaque=False)
                if _v:
                    _lines.append(_v)
            else:
                # Mechanism path (now capped at max_hops=2, so this is A -[r0]- X -[r1]- B
                # where X is a SHARED enzyme/target/transporter). Bridge relations always
                # point drug -> node, so both drugs connect INTO X: render the 2nd edge
                # REVERSED (B -> X, never X -> B) to avoid the false "X is metabolized by B".
                _n = len(_rl)
                _hops = []
                for _i in range(_n):
                    if _i + 1 >= len(_nm):
                        continue
                    if _i < (_n + 1) // 2:
                        _hops.append(_verbalize_kg_edge(_nm[_i], _rl[_i], _nm[_i + 1], drop_opaque=False))
                    else:
                        _hops.append(_verbalize_kg_edge(_nm[_i + 1], _rl[_i], _nm[_i], drop_opaque=False))
                if _hops and all(_hops):
                    _lines.append(" ".join(_hops))
        if _lines:
            _kp = "K" + str(len(items) + 1)
            if _is_direct:
                _hdr = "DDI DIRECT INTERACTION"
                _pre = f"Knowledge-graph interaction evidence for {_ddi_pair[0]} + {_ddi_pair[1]}:"
            else:
                _hdr = "DDI MECHANISTIC PATH"
                _pre = (
                    f"No direct interaction edge between {_ddi_pair[0]} and {_ddi_pair[1]} in "
                    f"the knowledge graph; possible interaction MECHANISM(S) via shared pathway:"
                )
            _body = _pre + "\n- " + "\n- ".join(_lines)
            display_text = (display_text or "") + f"\n\n=== {_hdr} ===\n[{_kp}] (kg) {_body}"
            items.append({
                "ref_id": _kp, "source": "kg",
                "title": f"Interaction {_ddi_pair[0]} ↔ {_ddi_pair[1]}",
                "text": _body, "_ddi_path": True,
            })
            logger.info("[retrieve_kg] DDI path (%s,%s): direct=%s +%d line(s)",
                        _ddi_pair[0], _ddi_pair[1], _is_direct, len(_lines))

    return _tool_result(display_text, items, graph, task_type=task_type, tool_name=tool_name, tool_args=tool_args)


def retrieve_records_sync(
    http_client,  # httpx.Client (sync)
    server_url: str,
    question: str,
    terms: List[str],
    tool_name: str = "query_actions",
    tool_args: Optional[Dict] = None,
    region: str = "GLOBAL",
    top_k_guideline: int = 8,
    max_subgraph_nodes: int = 30,
    include_drug_label: Optional[bool] = None,
    include_faers: Optional[bool] = None,
    include_meddra: Optional[bool] = None,
) -> Dict[str, Any]:
    """Sync wrapper: runs the async retrieve_records in a fresh event loop.
    This avoids async event loop conflicts when called from Ray actor threads.
    The sync httpx.Client is wrapped in a thin async adapter for compatibility."""
    import httpx

    # Create a thin async adapter around the sync client
    class _SyncAsyncAdapter:
        """Wraps sync httpx.Client to look like AsyncClient for the async functions."""
        def __init__(self, sync_client):
            self._c = sync_client

        async def post(self, url, **kwargs):
            return self._c.post(url, **kwargs)

        async def get(self, url, **kwargs):
            return self._c.get(url, **kwargs)

    adapter = _SyncAsyncAdapter(http_client)

    # Run in a fresh event loop (thread-safe, no conflict with Ray's loop)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(
            retrieve_records(
                http_client=adapter,
                server_url=server_url,
                question=question,
                terms=terms,
                tool_name=tool_name,
                tool_args=tool_args,
                region=region,
                top_k_guideline=top_k_guideline,
                max_subgraph_nodes=max_subgraph_nodes,
                include_drug_label=include_drug_label,
                include_faers=include_faers,
                include_meddra=include_meddra,
            )
        )
    finally:
        loop.close()


# ============================================================================
# VERL Tool Class
# ============================================================================

def _retrieve_all_sync(
    client,  # httpx.Client
    server: str,
    question: str,
    terms: List[str],
    tool_name: str,
    tool_args: Dict,
    region: str,
    top_k_guideline: int,
    max_subgraph_nodes: int,
    top_k_sections: int = 3,
) -> Dict[str, Any]:
    """Pure synchronous retrieval with tool result disk cache.

    Caches the FINAL result (display_text + items) for each unique (tool_name, args)
    combo. Avoids redundant server/API calls when the same query is made across
    different rollouts or training steps. Only caches non-empty results.
    """
    # Any env var that changes how results are RENDERED must enter the cache key,
    # or a code change keeps serving pre-change output.
    #
    # This is easy to misread as a code bug: a change to the rendering looks like
    # a no-op because the on-disk "tool_" cache is replaying the old output, and
    # the code being changed is never reached.
    #
    # Bumping the global render version would invalidate the entire cache and
    # slow down any RL run in flight, so instead the gate value is folded into
    # the key: a gated run gets its own namespace and the baseline cache is
    # untouched.
    _RENDER_ENV = "|".join(
        "%s=%s" % (k, os.getenv(k, ""))
        for k in ("PVIGIL_KG_DROP_UNTYPED_DDI",)
        if os.getenv(k)
    )
    _key_obj = {"t": tool_name, "a": tool_args, "r": region, "ks": top_k_sections,
                "v": _RETRIEVER_RENDER_SALT,
                # Without this an earlier case would be served a later case's
                # ungated result, and the date rule would be undone by a cache hit.
                "d": get_as_of_date()}
    if _RENDER_ENV:                      # add the field only when a gate is on, so
        _key_obj["e"] = _RENDER_ENV      # with gates off the key is byte-identical
    _cache_key = hashlib.sha256(
        json.dumps(_key_obj, sort_keys=True, default=str).encode()
    ).hexdigest()[:20]
    cached = _disk_cache_get("tool", _cache_key)
    if cached is not None and cached.get("items"):
        return cached

    result = _retrieve_all_sync_impl(client, server, question, terms, tool_name,
                                      tool_args, region, top_k_guideline, max_subgraph_nodes,
                                      top_k_sections)

    # Cache non-empty results to disk (never cache empty/error)
    if result.get("items"):
        _disk_cache_set("tool", _cache_key, result)
    return result


def _coerce_str(v) -> str:
    """Coerce any model-supplied value to a clean string. Defensive against
    wrong JSON types (list/int/bool/dict/None) that would otherwise crash
    downstream str methods. Empty/malformed → ''."""
    if v is None or isinstance(v, bool):
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, (int, float)):
        return str(v).strip()
    if isinstance(v, (list, tuple)):
        # Take the first string-coercible element (e.g. drug=["warfarin"] → "warfarin")
        for el in v:
            s = _coerce_str(el)
            if s: return s
        return ""
    if isinstance(v, dict):
        # Try common keys a model might nest under
        for k in ("name", "value", "drug", "term", "text"):
            if k in v:
                return _coerce_str(v[k])
        return ""
    # Fallback: repr
    try: return str(v).strip()
    except Exception: return ""


def _sanitize_tool_args(tool_args: Dict) -> Dict:
    """Return a shallow copy of tool_args with all string-expected fields
    coerced to str. Leaves list fields (drugs, adverse_events) alone but
    coerces their elements to str."""
    out = dict(tool_args or {})
    for k in ("drug", "concomitant_drug", "term", "entity", "query",
              "section", "adverse_event", "guideline_type", "region"):
        if k in out:
            out[k] = _coerce_str(out[k])
    for k in ("drugs", "adverse_events", "medical_terms", "guideline_keywords"):
        if k in out and isinstance(out[k], (list, tuple)):
            out[k] = [_coerce_str(x) for x in out[k] if _coerce_str(x)]
        elif k in out:
            s = _coerce_str(out[k])
            out[k] = [s] if s else []
    return out


def _retrieve_all_sync_impl(
    client, server, question, terms, tool_name, tool_args, region,
    top_k_guideline, max_subgraph_nodes, top_k_sections: int = 3,
) -> Dict[str, Any]:
    """Internal implementation — called by _retrieve_all_sync (which handles caching)."""
    # Defensive: coerce all str-expected args, so weird model outputs
    # (drug=[...], section=[...], term=42, etc.) don't crash downstream.
    tool_args = _sanitize_tool_args(tool_args)
    # A task_type the model stated explicitly wins over the detector. The
    # built-in detector returns only eight short names, while the rule table is
    # keyed by the long activity names, so a detector result matched for 2 of the
    # 21 activities and silently missed the rest. Only an explicit long name
    # reaches _lookup_rule_sections.
    task_type = (tool_args.get("task_type") or "").strip() or None
    if not task_type:
        task_type = detect_task_type(question, tool_args.get("query", ""))

    # ── tool name normalization ──
    # Map the query-action names to dispatch categories, preserving original for
    # special handling (guideline_type filter, KG relation filter, etc.)
    original_tool_name = tool_name
    _TOOL_MAP = {
        "search_drug_label": "retrieve_drug_label",
        "lookup_drug_pharmacology": "retrieve_drug_label",
        "search_pv_guideline": "retrieve_guideline",
        "search_clinical_guideline": "retrieve_guideline",
        "search_drug_adverse_effects": "retrieve_kg",
        "search_drug_interactions": "retrieve_kg",
        "search_drug_class_safety": "retrieve_kg",
        "search_faers_signal": "retrieve_faers",
        "lookup_meddra_code": "retrieve_meddra",
        # Routing for the fine-grained tools; the nine original names above are unchanged.
        "get_label_boxed_warning": "retrieve_drug_label",
        "get_label_adverse_reactions": "retrieve_drug_label",
        "get_label_warnings_and_precautions": "retrieve_drug_label",
        "get_label_contraindications": "retrieve_drug_label",
        "get_label_drug_interactions": "retrieve_drug_label",
        "get_label_indications_and_usage": "retrieve_drug_label",
        "get_label_clinical_pharmacology": "retrieve_drug_label",
        "get_label_use_in_specific_populations": "retrieve_drug_label",
        "get_label_pregnancy": "retrieve_drug_label",
        "get_label_description": "retrieve_drug_label",
        "get_label_warnings": "retrieve_drug_label",
        "get_label_pediatric_use": "retrieve_drug_label",
        "get_label_clinical_studies": "retrieve_drug_label",
        "get_label_geriatric_use": "retrieve_drug_label",
        "get_label_overdosage": "retrieve_drug_label",
        "get_label_dosage_and_administration": "retrieve_drug_label",
        "get_label_nonclinical_toxicology": "retrieve_drug_label",
        "search_pv_guideline_in_region": "retrieve_guideline",
        "search_pv_guideline_global_only": "retrieve_guideline",
        "search_pv_guideline_by_organization": "retrieve_guideline",
        "search_pv_guideline_multi_query": "retrieve_guideline",
        "search_clinical_guideline_in_region": "retrieve_guideline",
        "search_pv_guideline_for_task": "retrieve_guideline",
        "find_guideline_documents": "retrieve_guideline",
        "search_sections_in_guideline_documents": "retrieve_guideline",
        "list_guideline_regions": "retrieve_guideline",
        "find_mechanism_path_between": "retrieve_kg",
        "get_mechanism_subgraph_for_terms": "retrieve_kg",
        "check_mechanism_coherence": "retrieve_kg",
        "resolve_terms_to_kg_nodes": "retrieve_kg",
        "find_kg_entity_by_name": "retrieve_kg",
        "find_kg_entity_by_cui": "retrieve_kg",
        "get_faers_signal_for_drug_event": "retrieve_faers",
        "get_faers_profile_for_drug": "retrieve_faers",
        "lookup_meddra_term": "retrieve_meddra",
    }
    tool_name = _TOOL_MAP.get(tool_name, tool_name)

    # Apply per-action parameters based on original tool name.
    # For KG tools, we pass a SOFT "relation_intent" (set of keyword substrings)
    # and filter edges client-side — more robust than exact server-side match,
    # since KG relation names vary ("associated with", "interacts with",
    # "synergistic interaction", "target", etc.).
    # Fixed arguments injected for the fine-grained tools.
    if original_tool_name.startswith("get_label_"):
        tool_args = dict(tool_args)
        tool_args["section"] = original_tool_name[len("get_label_"):]
    elif original_tool_name == "search_pv_guideline_global_only":
        tool_args = dict(tool_args); tool_args["scope"] = "global"
        tool_args["guideline_type"] = "pv"; region = None
    elif original_tool_name == "search_clinical_guideline_in_region":
        tool_args = dict(tool_args); tool_args["guideline_type"] = "clinical"
    elif original_tool_name in ("search_pv_guideline_in_region",
                                "search_pv_guideline_by_organization",
                                "search_pv_guideline_multi_query",
                                "search_pv_guideline_for_task",
                                "find_guideline_documents",
                                "search_sections_in_guideline_documents"):
        tool_args = dict(tool_args); tool_args["guideline_type"] = "pv"
    elif original_tool_name == "find_mechanism_path_between":
        tool_args = dict(tool_args)
        tool_args.setdefault("max_hops", 2)
    elif original_tool_name == "get_faers_profile_for_drug":
        tool_args = dict(tool_args); tool_args.pop("event", None)

    if original_tool_name == "lookup_drug_pharmacology":
        tool_args = dict(tool_args)
        tool_args["section"] = "clinical_pharmacology"
        tool_args["relation_intent"] = ["target", "mechanism", "binds"]
    elif original_tool_name == "search_drug_adverse_effects":
        # Adverse-event edge filter. the earlier filter fetched all edges for a drug and
        # left them unfiltered ("interaction/contra/etc. all provide AE
        # context") — which polluted the [K1] block with treats/targets/
        # metabolized_by edges that the model then has to ignore. We now
        # apply an explicit allow-list of AE-relevant relation labels, soft-
        # matched (substring, case-insensitive) so we still catch label
        # variants like "has_adverse_effect", "adverse_reaction_of",
        # "side_effect", etc. Label + FAERS sources are unchanged.
        drug = tool_args.get("drug", tool_args.get("entity", ""))
        adverse_event = tool_args.get("adverse_event", "") or tool_args.get("term", "")
        # 1. drug label (adverse_reactions section)
        label = fetch_drug_label(drug, _ext_with_boxed(["adverse_reactions"])) if drug else None
        # 2. FAERS
        faers = _fetch_faers_sync(drug, adverse_event) if drug else None
        # 3. KG subgraph — fetch all, then apply AE allow-list client-side.
        subgraph_ae = {}
        if drug:
            try:
                resp = client.post("/retrieve_subgraph_by_terms", json={
                    "terms": [drug], "max_subgraph_nodes": max_subgraph_nodes,
                })
                resp.raise_for_status()
                subgraph_ae = resp.json()
            except Exception:
                pass

        # Allow-list of adverse-event relation types.
        #
        # Derived from the actual KG relation universe (see
        # PVAtlas's relation-type list, 42 distinct labels):
        #
        #   substring               rationale (matches real KG relation)
        #   --------               --------------------------------------
        #   side_effect / side effect   — generic AE synonym (defensive;
        #                                  this KG actually labels these
        #                                  as "adverse drug reaction" /
        #                                  "associated with" but other
        #                                  KB shards may use this form)
        #   adverse_reaction / adverse reaction — same
        #   adverse_effect / adverse effect — same
        #   adverse drug reaction  — KG has 203 such edges (high precision)
        #   has_adr / causes_adverse / may_cause — defensive synonyms
        #   causes                 — KG uses bare "causes" for AE in some sources
        #   associated_with / associated with — KG has 7.6M such edges; this is
        #                            the dominant generic "biomedical link"
        #                            label in primeKG-style KBs. We accept
        #                            it but rely on the drug-anchored seed
        #                            (the search starts from a drug node)
        #                            to keep results topical.
        #   contraindication       — KG has 18.5K such edges. Contraindications
        #                            are AE-adjacent ("don't give to patients
        #                            with X because Y harm"); useful for an AE
        #                            tool to surface absolute prohibitions.
        #   phenotype present      — KG has 16.4K such edges connecting drugs
        #                            and observed phenotypes; many of these
        #                            are AE phenotypes (e.g. rash, fatigue).
        #   indication             — DROPPED intentionally: this is the
        #                            therapeutic-use link (drug → treats →
        #                            disease), not an AE. Keeping it would
        #                            pollute the AE block.
        _AE_ALLOWLIST = (
            "side_effect", "side effect",
            "adverse_reaction", "adverse reaction",
            "adverse_effect", "adverse effect",
            "adverse drug reaction",         # 203 edges, high-precision
            "has_adr", "causes_adverse",
            "causes",
            "associated_with", "associated with",  # 7.6M edges, generic link
            "may_cause",
            "contraindication",              # 18.5K edges, AE-adjacent
            "phenotype present",             # 16.4K edges, drug-phenotype
        )
        if isinstance(subgraph_ae, dict):
            _sg = subgraph_ae.get("subgraph") or {}
            _edges = _sg.get("edges") or []
            if _edges:
                def _ae_match(e):
                    rel = (e.get("relation") or e.get("type") or e.get("label") or "").lower()
                    return any(k in rel for k in _AE_ALLOWLIST)
                _kept = [e for e in _edges if _ae_match(e)]
                logger.info("[search_drug_adverse_effects] AE allow-list: %d→%d edges kept",
                            len(_edges), len(_kept))
                _sg["edges"] = _kept
                subgraph_ae["subgraph"] = _sg

        # Format combined evidence pack
        display, items, graph = _format_evidence_pack(
            [], [], subgraph_ae, label, faers, None
        )
        if not items and not (label and label.get("found")) and not (faers and faers.get("found")):
            display = f"(No adverse-effect evidence found for {drug})"
        return _tool_result(display, items, graph, task_type=task_type, tool_name=original_tool_name, tool_args=tool_args)
    elif original_tool_name == "search_drug_interactions":
        # Pair-constrained interaction query. When `concomitant_drug` is
        # given, both drugs were previously queried separately then dumped the union of
        # every interaction edge for each — which buried the (much smaller,
        # much more useful) set of edges that connect the TWO specific drugs.
        # the graph is still queried for both drugs (to maximize recall on entity
        # resolution), but tags `_ddi_pair_filter` so the retrieve_kg branch
        # below keeps only edges whose endpoints are these two drug nodes.
        tool_args = dict(tool_args)
        entity = tool_args.get("drug", "")
        conc = tool_args.get("concomitant_drug", "")
        tool_args["entity"] = entity
        # Catches "interacts with", "interaction", "synergistic interaction",
        # "antagonistic interaction", etc.
        tool_args["relation_intent"] = ["interact", "synergistic", "antagonistic"]
        if conc:
            tool_args["_ddi_pair_filter"] = [str(entity).strip().lower(),
                                             str(conc).strip().lower()]
        if not terms and entity:
            terms = [entity] + ([conc] if conc else [])
    elif original_tool_name == "search_drug_class_safety":
        # Special handling: use RxNorm RxClass API for class lookup,
        # not KG (which doesn't have pharmacological class relations).
        drug = tool_args.get("drug", tool_args.get("entity", ""))
        class_result = _fetch_drug_class_safety(drug)
        if class_result.get("found"):
            class_name = class_result["class_name"]
            members = class_result.get("class_members", [])
            # Include [K1] (kg) prefix so the model knows the ref_id to cite,
            # and so reward's _build_evidence_map can parse it.
            body = (
                f"Drug: {drug}\n"
                f"Pharmacological class: {class_name} ({class_result.get('class_id','')})\n"
                f"Other drugs in this class: {', '.join(members[:10])}\n"
                f"To check if these drugs share the same adverse effect, "
                f"use search_drug_adverse_effects for each drug above."
            )
            display = f"=== DRUG CLASS SAFETY ===\n[K1] (kg) {body}"
            items = [{"ref_id": "K1", "source": "kg", "title": f"{drug} class: {class_name}",
                       "text": body, "node_name": drug}]
        else:
            display = f"(No pharmacological class found for {drug})"
            items = []
        return _tool_result(display, items, {"nodes": [], "edges": []}, task_type=task_type, tool_name=original_tool_name, tool_args=tool_args)

    # ── Route by tool_name (normalized) ──
    if tool_name == "retrieve_drug_label":
        drug = tool_args.get("drug", "")
        section = tool_args.get("section", "adverse_reactions")
        label = fetch_drug_label(drug, _ext_with_boxed([section])) if drug else None
        # For lookup_drug_pharmacology, also get KG mechanism edges — fetch all
        # and soft-filter by intent keyword on the client (same approach as
        # retrieve_kg branch).
        subgraph = {}
        if original_tool_name == "lookup_drug_pharmacology" and drug:
            _intent = tool_args.get("relation_intent") or ["target", "mechanism", "binds"]
            mech_keywords = [str(k).lower() for k in _intent if k]
            try:
                resp = client.post("/retrieve_subgraph_by_terms", json={
                    "terms": [drug], "max_subgraph_nodes": max_subgraph_nodes,
                })
                resp.raise_for_status()
                subgraph = resp.json()
            except Exception:
                pass
            # Client-side soft filter on edges.
            if mech_keywords and isinstance(subgraph, dict):
                _sg = subgraph.get("subgraph") or {}
                _edges = _sg.get("edges") or []
                if _edges:
                    _kept = [e for e in _edges if any(
                        k in (e.get("relation") or e.get("type") or e.get("label") or "").lower()
                        for k in mech_keywords
                    )]
                    _sg["edges"] = _kept
                    subgraph["subgraph"] = _sg
            if not subgraph.get("entities"):
                local_ents = _local_entity_lookup([drug])
                if local_ents:
                    subgraph = {"entities": local_ents, "subgraph": {"nodes": [], "edges": []}}
        display, items, graph = _format_evidence_pack([], [], subgraph, label, None, None)
        return _tool_result(display, items, graph, task_type=task_type, tool_name=original_tool_name, tool_args=tool_args)

    if tool_name == "retrieve_faers":
        drug = tool_args.get("drug", "")
        event = tool_args.get("event", "")
        faers = _fetch_faers_sync(drug, event)
        display, items, graph = _format_evidence_pack([], [], {}, None, faers, None)
        return _tool_result(display, items, graph, task_type=task_type, tool_name=original_tool_name, tool_args=tool_args)

    if tool_name == "retrieve_meddra":
        term = tool_args.get("term", "")
        meddra_fn = _get_meddra()
        meddra = meddra_fn(term) if term else {"found": False}
        display, items, graph = _format_evidence_pack([], [], {}, None, None, meddra)
        return _tool_result(display, items, graph, task_type=task_type, tool_name=original_tool_name, tool_args=tool_args)

    # ── For retrieve_guideline / retrieve_kg: call server directly ──
    guideline_query = tool_args.get("query", question[:500]) if tool_name == "retrieve_guideline" else question[:500]
    if not guideline_query or not guideline_query.strip():
        guideline_query = question[:500] or " ".join(terms[:5]) or "pharmacovigilance"

    # --- Guideline retrieval: two-stage (with the guideline_type filter) ---
    # search_pv_guideline → guideline_type="pv"
    # search_clinical_guideline → guideline_type="clinical"
    # retrieve_guideline (compatibility alias) → guideline_type=None (both)
    gl_type_filter = None
    if original_tool_name == "search_pv_guideline":
        gl_type_filter = "pv"
    elif original_tool_name == "search_clinical_guideline":
        gl_type_filter = "clinical"
    elif tool_args.get("guideline_type"):
        gl_type_filter = tool_args["guideline_type"]

    sections = []
    try:
        # Send task_type. TwoStageRetrieveRequest has always had the field, but the
        # production path never populated it, with two consequences: the server's
        # guideline boost table could not fire, and the authoritative rule-section
        # lookup had no exact task_type and fell back to fuzzy matching on the
        # query terms, which matches for almost none of the mapped activities.
        #
        # Three further fixes on this call:
        # (a) organization: the endpoint accepts it and we never sent it, so the
        #     by-organization search was an ordinary search. Filtering belongs on
        #     the server, where it applies while stage 1 selects documents rather
        #     than trimming results afterwards.
        # (b) scope: the endpoint does NOT accept it, so it is filtered client
        #     side on each item's scope field. The global-only search depends on
        #     this to really mean global.
        # (c) a top_k passed by the model used to be ignored in favour of the
        #     configured value.
        _org_filter = _coerce_str(tool_args.get("organization")).strip() or None
        _scope_filter = _coerce_str(tool_args.get("scope")).strip().lower() or None
        try:
            _want_k = int(tool_args.get("top_k") or tool_args.get("top_n") or top_k_sections)
        except (TypeError, ValueError):
            _want_k = top_k_sections
        _want_k = max(1, min(30, _want_k))
        # scope is filtered after the fact, so over-fetch: truncating first and
        # filtering second would usually come back empty. The endpoint caps at 30.
        _fetch_k = min(30, _want_k * 3) if _scope_filter else _want_k
        resp = client.post("/retrieve_two_stage", json={
            "query": guideline_query,
            "top_n_guidelines": 10,
            "top_k_sections": _fetch_k,
            "guideline_type": gl_type_filter,
            "region": region if region != "GLOBAL" else None,
            "organization": _org_filter,
            "task_type": task_type,   # computed near the top of this function
            # The rules of the episode travel with the query. Guidelines are
            # filtered by region here; a server that holds dated records also
            # uses this to return only what existed when the case was received.
            "as_of_date": get_as_of_date() or None,
        })
        resp.raise_for_status()
        data = resp.json()
        sections = data.get("sections", [])
        if _scope_filter:
            _kept = [x for x in sections
                     if str((x or {}).get("scope", "")).strip().lower() == _scope_filter]
            if _kept:
                sections = _kept
            else:
                # Do not fail silently: this scope has nothing in the candidate
                # set. Return unfiltered rather than empty, because an empty
                # return reads to the model as "no such rule exists".
                logger.warning("scope=%s matched 0 of %d candidates; returning "
                               "unfiltered",
                               _scope_filter, len(sections))
        sections = sections[:_want_k]
        logger.warning("[TWO-STAGE] %d guidelines → %d sections "
                       "(type=%s region=%s org=%s scope=%s k=%d)",
                       data.get("num_guidelines_matched", 0), len(sections),
                       gl_type_filter, region, _org_filter, _scope_filter, _want_k)
    except Exception as e:
        logger.warning("[TWO-STAGE] failed: %s: %s", type(e).__name__, e)

    # --- Subgraph: only for retrieve_kg ---
    subgraph = {}
    client_side_entities: List[Dict[str, Any]] = []
    # ddi_pair was only assigned inside the retrieve_kg branch below but is
    # read at function scope by the DDI path/mechanism block -> UnboundLocalError ("local
    # variable 'ddi_pair' referenced before assignment") for EVERY non-retrieve_kg tool call,
    # which aborted the search after retries (9396 occurrences in one run). Initialize here.
    ddi_pair = tool_args.get("_ddi_pair_filter") or None
    if tool_name == "retrieve_kg":
        entity = tool_args.get("entity", "")
        # Soft-match intent: list of lowercase keyword substrings. An edge is
        # kept if ANY substring appears in its relation label (case-insensitive).
        # This is robust to label variants ("associated with" / "interacts with" /
        # "synergistic interaction" / "target" etc.) without brittle exact match.
        _intent = tool_args.get("relation_intent")
        if isinstance(_intent, (list, tuple)):
            relation_keywords = [str(k).lower() for k in _intent if k]
        elif _intent:
            relation_keywords = [str(_intent).lower()]
        else:
            # Fallback: backward-compat with "relation" if someone still passes it.
            _rel = tool_args.get("relation", "")
            if isinstance(_rel, (list, tuple)):
                relation_keywords = [str(r).lower() for r in _rel if r]
            elif _rel:
                relation_keywords = [str(_rel).lower()]
            else:
                relation_keywords = []

        kg_terms = [entity] if entity else (terms[:3] if terms else [])
        # if both drugs were supplied for an interaction, request both at once
        # so the server expands the subgraph around BOTH drug nodes.
        ddi_pair = tool_args.get("_ddi_pair_filter") or None
        if ddi_pair:
            for d in ddi_pair:
                if d and d not in [t.lower() for t in kg_terms]:
                    kg_terms.append(d)
        if kg_terms:
            try:
                # NO server-side relation_types filter — KG relation names don't
                # map to our tool intents 1:1. Fetch all edges for the entity,
                # filter by keyword on the client.
                req_body = {
                    "terms": kg_terms,
                    "max_subgraph_nodes": max_subgraph_nodes,
                }
                resp = client.post("/retrieve_subgraph_by_terms", json=req_body)
                resp.raise_for_status()
                subgraph = resp.json()
            except Exception as e:
                logger.warning("[retrieve_kg] server call failed: %s: %s",
                               type(e).__name__, e)

        # Client-side soft edge filter: keep edges whose relation label contains
        # any intent keyword. If no intent specified, keep all.
        if relation_keywords and isinstance(subgraph, dict):
            sg = subgraph.get("subgraph") or {}
            edges = sg.get("edges") or []
            if edges:
                def _edge_matches(e):
                    rel = (e.get("relation") or e.get("type") or e.get("label") or "").lower()
                    return any(k in rel for k in relation_keywords)
                filtered = [e for e in edges if _edge_matches(e)]
                logger.info("[retrieve_kg] soft-filter %s: %d→%d edges kept",
                            relation_keywords, len(edges), len(filtered))
                sg["edges"] = filtered
                subgraph["subgraph"] = sg

        # Pair-constrained interaction edge filter. If a concomitant_drug
        # was supplied, keep only edges whose endpoints (by node_name lookup)
        # include BOTH drug surface forms. This narrows the [K1] payload to
        # actually-DDI evidence rather than every interaction either drug has
        # ever had. Fallback: if pair-filter leaves zero edges, retain the
        # relation-intent-filtered set so the model still gets context.
        if ddi_pair and len(ddi_pair) >= 2 and isinstance(subgraph, dict):
            sg = subgraph.get("subgraph") or {}
            edges = sg.get("edges") or []
            nodes = sg.get("nodes") or []
            id_to_name = {}
            for n in nodes:
                nid = n.get("id") or n.get("node_id")
                nm = (n.get("node_name") or n.get("title") or n.get("name") or nid or "")
                if nid:
                    id_to_name[nid] = str(nm).lower()
            d1, d2 = ddi_pair[0], ddi_pair[1]

            def _pair_match(e):
                s = id_to_name.get(e.get("source", e.get("from", "")), "")
                t = id_to_name.get(e.get("target", e.get("to", "")), "")
                has1 = (d1 in s) or (d1 in t)
                has2 = (d2 in s) or (d2 in t)
                return has1 and has2

            if edges:
                pair_edges = [e for e in edges if _pair_match(e)]
                logger.info("[retrieve_kg] DDI pair (%s,%s): %d→%d edges kept",
                            d1, d2, len(edges), len(pair_edges))
                # ALWAYS restrict to pair edges (even if that leaves 0). The old
                # `if pair_edges` kept the ENTIRE relation-intent set when no pair edge was
                # found, which dumped e.g. amiodarone↔{golimumab,entrectinib,...} hub noise
                # unrelated to the queried pair. The DDI path fallback below supplies the
                # real pair-specific evidence, so we drop the hub noise here.
                sg["edges"] = pair_edges
                subgraph["subgraph"] = sg

        # Client-side fallback: if server returned no entities, do local
        # by_name lookup in PVAtlas entity indexes (drug / disease / symptom /
        # adverse_event). This bypasses the broken server-side scispaCy/CUI
        # resolution path and gives the model REAL K-prefixed evidence items.
        server_entities = []
        if isinstance(subgraph, dict):
            server_entities = subgraph.get("entities") or []
        if not server_entities:
            client_side_entities = _local_entity_lookup(kg_terms)

    # --- Drug label: only for retrieve_drug_label (already handled above) ---
    label = None

    # Merge client-side entities with the `entities` arg to _format_evidence_pack
    display, items, graph = _format_evidence_pack(
        sections[:top_k_sections], client_side_entities, subgraph, label, None, None,
    )

    # ── DDI PATH evidence ──────────────────────────────────────────
    # For a drug-PAIR interaction query, the subgraph pair-filter is unreliable
    # (entity resolution / 1-hop cap can miss a direct edge that exists, and then
    # dump hub noise). So for every pair we ALWAYS ask the server for the shortest
    # PAIR-SPECIFIC path via /retrieve_path_between, which resolves both drugs and
    # returns exactly the edge(s) connecting them — a DIRECT interaction edge if
    # one exists, else a mechanistic path (shared enzyme/target/transporter). We
    # verbalize it into a [K] evidence line so the model gets the RIGHT pair fact
    # ("Warfarin has a synergistic interaction with amiodarone" / "X inhibits the
    # enzyme that metabolizes Y") instead of hub noise or nothing. Never raises.
    if ddi_pair and len(ddi_pair) >= 2:
        # Two queries: (1) default shortest path → the DIRECT interaction edge if the KG
        # has one; (2) mechanistic-BRIDGE-only path → WHY they interact (shared
        # enzyme/target/transporter), which is more informative for reasoning and is
        # returned EVEN WHEN a direct edge exists ("they interact" + "because both are
        # metabolized by CYP2C9"). Node names come back as full text (e.g. "cytochrome
        # P450 family 2 subfamily C member 9"), never raw IDs.
        _BRIDGE = ["target", "enzyme", "transporter", "carrier", "inhibitor", "agonist",
                   "antagonist", "blocker", "substrate", "modulator",
                   "positive allosteric modulator", "negative allosteric modulator",
                   "partial agonist", "inverse agonist", "activator"]

        def _qpath(allowed=None):
            try:
                _b = {"terms_a": [ddi_pair[0]], "terms_b": [ddi_pair[1]], "max_hops": 2, "k": 3}
                if allowed:
                    _b["allowed_rels"] = allowed
                return (client.post("/retrieve_path_between", json=_b).json() or {}).get("paths") or []
            except Exception as _e:  # noqa: BLE001
                logger.warning("[retrieve_kg] DDI path query failed: %s", str(_e)[:120])
                return []

        def _verb(paths):
            _o = []
            for _p in paths[:3]:
                _nm = _p.get("names") or []
                _rl = _p.get("rels") or []
                if len(_nm) < 2:
                    continue
                # max_hops=2, so mechanism is A -[r0]- X -[r1]- B (shared node X). Bridge
                # relations point drug->node, so both drugs connect INTO X: render 2nd edge
                # REVERSED (B -> X) to avoid the false "X is metabolized by B".
                _n = len(_rl); _hops = []
                for _i in range(_n):
                    if _i + 1 >= len(_nm): continue
                    if _i < (_n + 1) // 2:
                        _hops.append(_verbalize_kg_edge(_nm[_i], _rl[_i], _nm[_i + 1], drop_opaque=False))
                    else:
                        _hops.append(_verbalize_kg_edge(_nm[_i + 1], _rl[_i], _nm[_i], drop_opaque=False))
                if _hops and all(_hops):
                    _o.append(" ".join(_hops))
            return _o

        _direct_paths = _qpath()
        _mech_paths = _qpath(_BRIDGE)
        # (1) DIRECT interaction edge (single-hop interaction relation)
        _direct = []
        for _p in _direct_paths[:3]:
            _rl = _p.get("rels") or []
            if len(_rl) == 1 and any(k in _rl[0].lower() for k in ("interact", "synerg", "antagonist")):
                _direct += _verb([_p])
        # (2) MECHANISM (shared enzyme/target/transporter — bridge relations only)
        _mech = _verb(_mech_paths)

        # Add the pair paths to evidence_graph with real node IDs so graph_alignment
        # (which reads source/target IDs) can credit reasoning that follows the DDI
        # mechanism, and downstream visualization can draw it. Names kept for readability.
        try:
            _ge = graph.setdefault("edges", []) if isinstance(graph, dict) else None
            if _ge is not None:
                for _p in (_direct_paths[:3] + _mech_paths[:3]):
                    _ids = _p.get("node_ids") or _p.get("names") or []
                    _nms = _p.get("names") or []
                    _rls = _p.get("rels") or []
                    for _i in range(len(_rls)):
                        if _i + 1 < len(_ids):
                            _ge.append({
                                "source": _ids[_i], "target": _ids[_i + 1],
                                "relation": _rls[_i],
                                "source_name": _nms[_i] if _i < len(_nms) else _ids[_i],
                                "target_name": _nms[_i + 1] if _i + 1 < len(_nms) else _ids[_i + 1],
                                "_ddi_path": True,
                            })
        except Exception:  # noqa: BLE001
            pass

        _sections = []
        if _direct:
            _sections.append(("DDI DIRECT INTERACTION",
                              f"Knowledge-graph interaction evidence for {ddi_pair[0]} + {ddi_pair[1]}:",
                              _direct))
        if _mech:
            _sections.append(("DDI MECHANISM",
                              f"Possible interaction MECHANISM(S) between {ddi_pair[0]} and "
                              f"{ddi_pair[1]} via shared pathway (both act on / are metabolized by):",
                              _mech))
        for _hdr, _pre, _lines in _sections:
            _kp = "K" + str(len(items) + 1)
            _body = _pre + "\n- " + "\n- ".join(_lines)
            display = (display or "") + f"\n\n=== {_hdr} ===\n[{_kp}] (kg) {_body}"
            items.append({
                "ref_id": _kp, "source": "kg",
                "title": f"Interaction {ddi_pair[0]} ↔ {ddi_pair[1]}",
                "text": _body, "_ddi_path": True,
            })
        if _sections:
            logger.info("[retrieve_kg] DDI evidence (%s,%s): direct=%d mech=%d",
                        ddi_pair[0], ddi_pair[1], len(_direct), len(_mech))

    return _tool_result(display, items, graph, task_type=task_type, tool_name=original_tool_name, tool_args=tool_args)


# ══════════════════════════════════════════════════════════════════════
# Local tools (Tool_RAG, resolve_drug_name). Their indexes live in the optional
# extension pack, loaded lazily and cached per process.
# ══════════════════════════════════════════════════════════════════════
# Tool_RAG, resolve_drug_name and the region inventory live in PVAtlas, because
# they are rules of the environment rather than parts of the agent. They are
# used when the pvatlas package is installed; PVIGIL_EXT_DIR is the fallback for
# a checkout that is not on the path.
#
# When neither is available these tools raise, visibly. The alternative --
# returning an empty result -- is far worse: the agent reads "no data" as "no
# such thing exists" and argues from an absence that is an installation error.
_EXT_DIR = os.environ.get("PVIGIL_EXT_DIR", "")


def _require_extensions(what: str) -> str:
    """Make the PVAtlas action rules importable, or say exactly what is missing."""
    try:
        import pvatlas  # noqa: F401
        return ""
    except ImportError:
        pass
    if not _EXT_DIR:
        raise RuntimeError(
            f"{what} needs PVAtlas. Install it (pip install -e path/to/PVAtlas) "
            f"or set PVIGIL_EXT_DIR to a PVAtlas checkout.")
    src = os.path.join(_EXT_DIR, "src")
    if os.path.isdir(src) and src not in sys.path:
        sys.path.insert(0, src)
    return _EXT_DIR
_EXT_TOOLRAG = None
_EXT_RESOLVER = None


def _ext_toolrag():
    global _EXT_TOOLRAG
    if _EXT_TOOLRAG is None:
        _require_extensions("Tool_RAG")
        from pvatlas.actions.tool_rag import ToolRAG
        from ..data.tool_schemas import TOOL_CONFIG_YAML
        _cfg = os.environ.get("PVIGIL_TOOLRAG_CONFIG") or str(TOOL_CONFIG_YAML)
        _EXT_TOOLRAG = ToolRAG(
            _cfg,
            scorer=os.environ.get("PVIGIL_TOOLRAG_SCORER", "keyword"),
            # A larger k so that one call suffices: with a small k the model spends
            # a large part of its action budget calling Tool_RAG again.
            step_rag_num=int(os.environ.get("PVIGIL_TOOLRAG_STEP_K", "20")),
            init_rag_num=int(os.environ.get("PVIGIL_TOOLRAG_INIT_K", "0")),
        )
        logger.warning("[ext] ToolRAG ready: %d tools, scorer=%s, step_k=%d",
                       len(_EXT_TOOLRAG.names), _EXT_TOOLRAG.scorer, _EXT_TOOLRAG.step_rag_num)
    return _EXT_TOOLRAG


def _ext_drug_resolver():
    global _EXT_RESOLVER
    if _EXT_RESOLVER is None:
        _require_extensions("resolve_drug_name")
        from pvatlas.actions.drug_names import DrugNameResolver
        _EXT_RESOLVER = DrugNameResolver()
        logger.warning("[ext] DrugNameResolver ready")
    return _EXT_RESOLVER


_REGION_INVENTORY = None


def _ext_region_inventory() -> str:
    """The real inventory of the guideline corpus.

    The data and the tool enum come from the same file, so the values the model
    can choose from always match what the server can actually filter to.

    The document COUNTS are the point: the model needs to know whether a
    jurisdiction has local guidance at all, rather than receiving a global
    standard and treating it as that country's rule. That is the worst kind of
    error this system can make.
    """
    global _REGION_INVENTORY
    if _REGION_INVENTORY is None:
        # Written by `python -m pvatlas.actions.region_inventory`, which derives
        # it from the index rather than from a hand-written list.
        p = os.environ.get("PVIGIL_REGION_INVENTORY") or os.path.join(
            _EXT_DIR or ".", "region_inventory.json")
        with open(p) as f:
            _REGION_INVENTORY = json.load(f)
    t = _REGION_INVENTORY
    rpv, rcl = t["region_pv"], t["region_clinical"]
    # GLOBAL is listed separately: it is not a jurisdiction, and mixing it into
    # the region list would contradict the note below.
    regions = sorted((set(rpv) | set(rcl)) - {"GLOBAL"},
                     key=lambda k: -(rpv.get(k, 0) + rcl.get(k, 0)))
    return json.dumps({
        "corpus": {"pv_regulatory_guidelines": t["n_pv"],
                   "clinical_guidelines": t["n_clinical"]},
        "global_standards_not_a_region": {
            "pv_guidelines": rpv.get("GLOBAL", 0),
            "clinical_guidelines": rcl.get("GLOBAL", 0),
            "how_to_search": "search_pv_guideline_global_only"},
        "regions": [{"token": k, "pv_guidelines": rpv.get(k, 0),
                     "clinical_guidelines": rcl.get(k, 0)} for k in regions],
        "organizations": [{"token": k, "pv_guidelines": v,
                           "clinical_guidelines": t["org_clinical"].get(k, 0)}
                          for k, v in sorted(t["org_pv"].items(), key=lambda kv: -kv[1])],
        "scopes": t["scopes"],
        "note": ("GLOBAL is not a region filter — it means no jurisdiction constraint. "
                 "Use search_pv_guideline_global_only for the ICH/WHO/CIOMS standards. "
                 "A region absent from this list, or with 0 pv_guidelines, has NO local PV "
                 "guidance here: do not present a global rule as that jurisdiction's "
                 "requirement — state that no local guidance was retrievable."),
    }, ensure_ascii=False)


def _local_tool(tool_name: str, params: dict, question: str) -> str:
    """A local tool. The response deliberately carries no evidence_pack and no
    items, so it never enters the evidence pool and cannot be cited."""
    try:
        if tool_name == "Tool_RAG":
            q = (params.get("query") or params.get("question") or question or "").strip()
            if not q:
                return json.dumps({"error": "Tool_RAG needs a `query`: one sentence saying "
                                            "what information you are missing."})
            tr = _ext_toolrag()
            picked, schemas = tr.retrieve(q)
            return tr.format_response(q, picked, schemas)
        if tool_name == "list_guideline_regions":
            return _ext_region_inventory()
        # resolve_drug_name
        nm = (params.get("name") or params.get("drug") or params.get("query")
              or question or "").strip()
        if not nm:
            return json.dumps({"error": "resolve_drug_name needs a `name`."})
        return json.dumps(_ext_drug_resolver().resolve(nm), ensure_ascii=False)
    except Exception as e:
        logger.exception("[ext] local tool %s failed", tool_name)
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


class PVAtlasQueryTool(BaseTool):
    """
    The nine query actions, as one verl tool with stable source identifiers.

    Drop-in replacement for PVAtlasQueryTool.
    Exposes the same 9-tool surface (search_pv_guideline, search_drug_label,
    etc.) with the same arg schemas and the same evidence-pack text format
    ([L1]/[G1]/[K1] prefixes byte-identical), so the SFT'd model needs no
    re-training. Only backend retrieve logic changes.
    """

    name = "query_actions"

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        # Prefer env var PVATLAS_BASE_URL (set in container by run_2node_training.sh)
        # over the yaml default, so multi-node runs route to head node correctly.
        import os as _os
        _env_url = _os.environ.get("PVATLAS_BASE_URL", "").strip()
        self.server_url = _env_url or config.get("server_url", "http://localhost:8010")
        self.timeout = int(config.get("timeout", 600))
        self.top_k_guideline = int(config.get("top_k_guideline", 8))
        # top_k_sections: how many guideline SECTIONS the two-stage retrieval
        # surfaces to the model. Was previously dead config — the code passed
        # top_k_guideline (8) for both. Now honored; yaml sets it to 3.
        self.top_k_sections = int(config.get("top_k_sections", 3))
        self.max_subgraph_nodes = int(config.get("max_subgraph_nodes", 30))
        self._http_client = None
        logger.warning(
            "[PVAtlasQueryTool] LOADED — server=%s timeout=%s (stable real ref_ids + structured_evidence JSON)",
            self.server_url, self.timeout,
        )

    def _get_sync_client(self):
        """Sync httpx.Client."""
        if self._http_client is None:
            import httpx
            self._http_client = httpx.Client(
                base_url=self.server_url,
                timeout=self.timeout,
            )
        return self._http_client

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(self, instance_id=None, create_kwargs=None, **kwargs):
        if instance_id is None:
            instance_id = "default"
        return instance_id, ToolResponse(text=json.dumps({"instance_id": instance_id}))

    async def execute(self, instance_id=None, parameters=None, **kwargs):
        params = parameters or kwargs.get("arguments", {})
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except (json.JSONDecodeError, TypeError):
                params = {}

        # Use self.name (set by BaseTool.__init__ from tool_schema.function.name)
        # so each tool instance dispatches correctly (e.g. "search_drug_label").
        tool_name = self.name

        # Build question/terms from tool-specific args (model doesn't pass these)
        # The fine-grained tools name their argument `question`, which fits asking a
        # full question better. Older code read only `query`, so a new tool would
        # receive an empty one. Both are accepted, `query` wins.
        question = params.get("query") or params.get("question") or ""
        drug = params.get("drug", "")
        concomitant_drug = params.get("concomitant_drug", "")
        term = params.get("term", "")
        terms = []
        if drug:
            terms.append(drug)
        if concomitant_drug:
            terms.append(concomitant_drug)
        if term:
            terms.append(term)
        # Do not default region to "GLOBAL". The retriever treats GLOBAL as "no
        # filter", so that default means the region filter never runs while every
        # guideline call looks, in the logs, as though it carried a region.
        region = params.get("region") or None

        # The date of the case. The agent loop sets it from the case; it is not
        # in any tool schema, so the model can neither pass it nor widen it.
        as_of = params.pop("as_of_date", "") or ""

        logger.info("[TOOL_CALL] tool=%s args=%s terms=%s question=%s",
                     tool_name, {k: v for k, v in params.items() if k != "question"},
                     terms, question[:100] if question else "")

        # Local tools do not reach the retrieval server.
        #
        # Tool_RAG and resolve_drug_name are local index lookups. They return
        # through _local_tool, and their response carries no evidence_pack and no
        # items, so the agent never files them under retrieved_evidence. A tool
        # schema or a drug name therefore cannot become a citable ref_id and
        # corrupt the citation and grounding metrics.
        if tool_name in ("Tool_RAG", "resolve_drug_name", "list_guideline_regions"):
            _res = _local_tool(tool_name, params, question)
            logger.info("[TOOL_RESULT] tool=%s LOCAL len=%d", tool_name, len(_res))
            return ToolResponse(text=_res), 0.0, {}

        client = self._get_sync_client()
        server = self.server_url

        # Pure sync retrieval — no async wrappers, no event loop tricks.
        # Runs in thread pool to avoid blocking the Ray actor's event loop.
        def _do_retrieve():
            # run_in_executor does not carry the context into the worker
            # thread, so the date rule is set here, inside the thread that
            # actually issues the queries, and not in the caller.
            token = set_as_of_date(as_of)
            try:
                return _retrieve_all_sync(
                    client, server, question, terms, tool_name, params,
                    region, self.top_k_guideline, self.max_subgraph_nodes,
                    self.top_k_sections,
                )
            finally:
                reset_as_of_date(token)

        result = await asyncio.get_event_loop().run_in_executor(None, _do_retrieve)
        n_items = len(result.get("items", [])) if isinstance(result, dict) else 0
        display_len = len(result.get("display_text", "")) if isinstance(result, dict) else 0
        logger.info("[TOOL_RESULT] tool=%s items=%d display_len=%d", tool_name, n_items, display_len)
        return ToolResponse(text=json.dumps(result, default=str)), 0.0, {}
