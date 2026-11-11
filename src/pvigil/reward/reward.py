"""The reward of the environment, as published.

    r = g_format * [ (a_c * s_correct
                      + g_correct * g_valid * a_p * P
                      - b_nr * s_nr) * Q ]
        - gamma_L * L

  s_correct  1 when the final answer is correct
  P          the weighted mean of the verifier scores
  Q          the product of the multiplicative penalties
  s_nr       1 when the episode answered without issuing a query
  L          the length overrun of the reasoning blocks

  g_format   0 with no final answer, 0.1 for an answer alone, 0.5 for an
             answer with either reasoning or a query, 1.0 with both
  g_correct  0.3 + 0.7 * s_correct, so a wrong answer still carries some
             gradient on hard tasks but can never out-earn a right one
  g_valid    the fraction of attached records that the queries of this episode
             actually returned -- an episode that cites what it never
             retrieved banks no verifier score

The verifiers check three things: whether each attached record was returned in
that episode, whether it supports the step it is attached to, and how much of
the reasoning trace leads to the answer.

WEIGHTS. There is one set of weights, PUBLISHED_WEIGHTS, and it is the one the
paper lists. The three penalties multiply the reward, as the product Q.

Entry point: compute_score, which verl calls. It reads the rollout trace from
extra_info["_trace"], which the agent loop writes.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ---------- NLI server config (used by reward_coherence layer 2) -----------
NLI_SERVER_URL = os.getenv("NLI_SERVER_URL", "http://localhost:8020")
NLI_TIMEOUT = float(os.getenv("NLI_TIMEOUT", "10"))


_WARNED: set = set()


def _warn_once(key: str, msg: str, *args) -> None:
    """Warn the first time only.

    Both calls below happen once per scored rollout, so a verifier service that
    is simply not running turns a run's log into thousands of identical stack
    traces and the real errors are lost in them. The condition is reported in
    the diagnostics either way (fell_back / jaccard fallback), which is where a
    run should be read from.
    """
    if key in _WARNED:
        logger.debug(msg, *args)
        return
    _WARNED.add(key)
    logger.warning(msg + "  (reported once; further occurrences at DEBUG)", *args)


def _nli_batch_call(pairs: list) -> tuple:
    """Batch NLI call. Returns (results, fell_back).

    Each pair is (premise, hypothesis). Returns list of dicts with
    {entailment_prob, neutral_prob, contradiction_prob}. On HTTP error,
    returns optimistic fallback (entail=0.5, neutral=0.4, contradict=0.1).

    fell_back=True signals the NLI server was unreachable — surface to wandb
    so silent NLI degradation is visible (a 0.45 plateau would otherwise be
    indistinguishable from real "neutral" predictions).
    """
    if not pairs:
        return [], False
    fallback = {"entailment_prob": 0.5, "neutral_prob": 0.4, "contradiction_prob": 0.1}
    try:
        import requests
        r = requests.post(
            f"{NLI_SERVER_URL}/verify",
            json={"pairs": [[str(p[0])[:1024], str(p[1])[:1024]] for p in pairs]},
            timeout=NLI_TIMEOUT,
        )
        if r.ok:
            results = r.json().get("results", [])
            normalized = []
            for d in results:
                normalized.append({
                    "entailment_prob": float(d.get("entailment_prob", 0.5)),
                    "neutral_prob": float(d.get("neutral_prob", 0.4)),
                    "contradiction_prob": float(d.get("contradiction_prob", 0.1)),
                })
            if len(normalized) == len(pairs):
                return normalized, False
    except Exception as e:
        _warn_once("nli", "NLI server unreachable, scoring with the neutral fallback: %s", e)
    return [fallback] * len(pairs), True


def _relevance_batch_call(pairs: list):
    """Batch cross-encoder relevance call → list[float] in [0,1], or None on failure.

    Each pair is (query, passage). Returns None (NOT a fallback list) so callers can
    fall back to jaccard. Used for evidence_relevance, query_quality, grounding gate.
    """
    if not pairs:
        return []
    try:
        import requests
        r = requests.post(
            f"{NLI_SERVER_URL}/relevance",
            json={"pairs": [[str(p[0])[:1024], str(p[1])[:1024]] for p in pairs]},
            timeout=NLI_TIMEOUT,
        )
        if r.ok:
            scores = r.json().get("scores", [])
            if len(scores) == len(pairs):
                return [float(s) for s in scores]
    except Exception as e:
        _warn_once("rel", "relevance server unreachable, falling back to jaccard: %s", e)
    return None


# ---------- Default weights ------------------------------------------------

# The published weights. Named here exactly as the paper names them, so the
# table and the code can be read side by side.
PUBLISHED_WEIGHTS = {
    # top level
    "alpha_correctness":            1.5,   # a_c, weight of a correct answer
    "alpha_process_total":          1.5,   # a_p, weight of the verifier mean P
    "beta_no_retrieval":            0.3,   # b_nr, answering without a query
    "gamma_length":                 0.1,   # gamma_L, length penalty

    # verifiers: record supports its step
    "alpha_coherence":              0.6,   # coherence, word overlap and NLI
    "alpha_evidence_utilization":   0.6,   # record use
    "alpha_evidence_relevance":     0.5,   # record relevance, cross encoder
    "alpha_citation_breadth":       0.25,  # attachment breadth
    "alpha_cited_tool_diversity":   0.1,   # source diversity
    # verifiers: the trace leads to the answer
    "alpha_process_verification":   1.0,   # process order
    "alpha_stepwise_groundedness":  0.8,   # step support
    # verifiers: queries
    "alpha_query_quality":          0.2,   # query quality

    # multiplicative penalties, the product Q
    "beta_process_violation":       0.5,   # scale by 1 - 0.5 p
    "beta_under_grounded_steps":    0.5,   # scale by 1 - 0.5 p
    "beta_citation_stuffing":       0.35,  # scale by 1 - 0.35 p

    # terms the paper does not carry. compute_reward reads these keys, so they
    # are present and zero; the reward is the published equation either way.
    "alpha_faithfulness":           0.0,
    "alpha_answer_alignment":       0.0,
    "alpha_think_analysis":         0.0,
    "alpha_tool_diversity":         0.0,
    "alpha_tool_appropriateness":   0.0,
    "alpha_tool_match":             0.0,
    "alpha_graph_alignment":        0.0,
    "alpha_judge_support":          0.0,
    "alpha_judge_coherence":        0.0,
    "alpha_judge_answer_alignment": 0.0,
    "beta_empty_think":             0.0,
    "beta_citation_integrity":      0.0,
    "beta_process_violation_add":   0.0,
    "beta_citation_stuffing_add":   0.0,
}

# The weights compute_reward uses when the caller passes none. There is one
# set, and it is the paper's.
DEFAULT_WEIGHTS = PUBLISHED_WEIGHTS

# g_correct = CORRECTNESS_GATE_FLOOR + (1 - floor) * s_correct.
CORRECTNESS_GATE_FLOOR = 0.3

# The format gate. Four values, read off what the episode produced.
FORMAT_GATE_NO_ANSWER = 0.0
FORMAT_GATE_ANSWER_ONLY = 0.1
FORMAT_GATE_ANSWER_PLUS_ONE = 0.5
FORMAT_GATE_ANSWER_PLUS_BOTH = 1.0

# The length penalty. L is the overrun past LENGTH_FREE_WORDS, in units of
# LENGTH_SCALE_WORDS, capped so one long trace cannot erase a correct answer.
# Counted in words over the <reasoning> blocks only: planning inside <think> is
# free, and the records a query returns are never counted, so querying more is
# never penalised.
LENGTH_FREE_WORDS = int(os.environ.get("PVIGIL_LENGTH_FREE_WORDS", "600"))
LENGTH_SCALE_WORDS = int(os.environ.get("PVIGIL_LENGTH_SCALE_WORDS", "600"))
LENGTH_PENALTY_CAP = float(os.environ.get("PVIGIL_LENGTH_PENALTY_CAP", "1.0"))


def format_gate(trace: dict) -> float:
    """g_format: what the episode produced, structurally.

    No final answer scores zero, and nothing downstream can recover it. An
    answer on its own scores 0.1; an answer with reasoning OR a query scores
    0.5; an answer with both scores 1.0.
    """
    answer = (trace.get("predicted") or "").strip() or _answer_block(trace)
    if not answer:
        return FORMAT_GATE_NO_ANSWER
    has_reasoning = bool(parse_reasoning_blocks(trace.get("full_trace") or ""))
    has_query = int(trace.get("num_tool_calls") or 0) > 0 or bool(trace.get("tool_calls"))
    if has_reasoning and has_query:
        return FORMAT_GATE_ANSWER_PLUS_BOTH
    if has_reasoning or has_query:
        return FORMAT_GATE_ANSWER_PLUS_ONE
    return FORMAT_GATE_ANSWER_ONLY


_ANSWER_BLOCK_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _answer_block(trace: dict) -> str:
    m = _ANSWER_BLOCK_RE.search(trace.get("full_trace") or "")
    return m.group(1).strip() if m else ""


def length_overrun(trace: dict) -> float:
    """L: how far the reasoning runs past the free allowance, in scale units.

    Counted over the reasoning blocks and not the whole trace, so that planning
    inside <think> stays free -- it is where the model is supposed to think.
    """
    words = sum(len(b.split()) for b in parse_reasoning_blocks(trace.get("full_trace") or ""))
    if words <= LENGTH_FREE_WORDS:
        return 0.0
    return min(LENGTH_PENALTY_CAP,
               (words - LENGTH_FREE_WORDS) / max(1, LENGTH_SCALE_WORDS))

# Task → expected/tolerated tool sets (mirror of evidence grounding eval Dim 3a)
TASK_TOOL_MAP: dict = {
    "signal_prioritization":     {"expected": {"search_pv_guideline","search_faers_signal","search_drug_adverse_effects"}, "tolerated": {"search_drug_label"}},
    "signal_validation":         {"expected": {"search_pv_guideline","search_faers_signal","search_drug_adverse_effects"}, "tolerated": {"search_drug_label"}},
    "signal_detection":          {"expected": {"search_faers_signal","search_drug_adverse_effects"}, "tolerated": {"search_pv_guideline","search_drug_label"}},
    "benefit_risk_assessment":   {"expected": {"search_drug_label","search_pv_guideline","search_clinical_guideline"}, "tolerated": {"search_drug_adverse_effects","search_drug_class_safety"}},
    "risk_characterization":    {"expected": {"search_drug_adverse_effects","search_drug_label","search_drug_class_safety"}, "tolerated": {"search_pv_guideline"}},
    "drug_interaction_assessment": {"expected": {"search_drug_interactions","search_drug_label","lookup_drug_pharmacology"}, "tolerated": {"search_drug_adverse_effects"}},
    "adr_type_classification":  {"expected": {"search_drug_adverse_effects","search_drug_label","search_pv_guideline"}, "tolerated": {"lookup_meddra_code"}},
    "causality_assessment":     {"expected": {"search_pv_guideline","search_drug_label","search_drug_adverse_effects"}, "tolerated": {"lookup_drug_pharmacology"}},
    "seriousness_assessment":   {"expected": {"search_pv_guideline","search_drug_label"}, "tolerated": {"search_drug_adverse_effects"}},
    "expectedness_assessment":  {"expected": {"search_drug_label","search_pv_guideline"}, "tolerated": {"search_drug_adverse_effects"}},
    "meddra_coding":            {"expected": {"lookup_meddra_code"}, "tolerated": {"search_drug_adverse_effects"}},
    "case_validity":            {"expected": {"search_pv_guideline"}, "tolerated": {"search_drug_label"}},
    "case_narrative":           {"expected": {"search_drug_label","search_drug_adverse_effects"}, "tolerated": {"search_pv_guideline","lookup_meddra_code"}},
    "dili_assessment":          {"expected": {"search_drug_label","search_drug_adverse_effects","search_pv_guideline"}, "tolerated": {"lookup_drug_pharmacology"}},
    "pregnancy_safety":         {"expected": {"search_drug_label","search_pv_guideline","search_clinical_guideline"}, "tolerated": {"search_drug_adverse_effects"}},
    "pediatric_assessment":     {"expected": {"search_drug_label","search_clinical_guideline","search_pv_guideline"}, "tolerated": {"search_drug_adverse_effects"}},
    "expedited_reporting":      {"expected": {"search_pv_guideline"}, "tolerated": {"search_drug_label"}},
    "followup_assessment":      {"expected": {"search_pv_guideline"}, "tolerated": {"search_drug_label","search_drug_adverse_effects"}},
    "emerging_risk":            {"expected": {"search_pv_guideline","search_faers_signal","search_drug_adverse_effects"}, "tolerated": {"search_drug_label","search_drug_class_safety"}},
    "confounding_analysis":     {"expected": {"search_drug_label","search_drug_adverse_effects","search_pv_guideline"}, "tolerated": {"lookup_drug_pharmacology"}},
    "medication_error":         {"expected": {"search_pv_guideline","search_drug_label"}, "tolerated": {}},
}

# A reference set of query actions per activity, used by reward_tool_match, which
# scores recall over it: |called n target| / |target|. Weight 0 by default.
GPT_TARGET_TOOLS: dict = {
    "signal_prioritization":       {"search_drug_label","search_drug_adverse_effects","search_pv_guideline","search_faers_signal","search_drug_class_safety","search_drug_interactions"},
    "adr_type_classification":     {"search_drug_label","search_drug_adverse_effects","lookup_drug_pharmacology","search_drug_class_safety","search_pv_guideline"},
    "drug_interaction_assessment": {"search_drug_label","search_drug_interactions","lookup_drug_pharmacology"},
    "expectedness_assessment":     {"search_drug_label","search_drug_adverse_effects","search_pv_guideline","lookup_meddra_code"},
    "causality_assessment":        {"search_pv_guideline","search_drug_label","search_drug_adverse_effects"},
    "benefit_risk_assessment":     {"search_drug_label","search_drug_adverse_effects","search_drug_interactions","search_clinical_guideline","search_drug_class_safety"},
    "expedited_reporting":         {"search_pv_guideline","search_drug_label","search_drug_adverse_effects"},
    "confounding_analysis":        {"search_drug_label","search_drug_adverse_effects","search_drug_interactions","search_clinical_guideline"},
    "seriousness_assessment":      {"search_pv_guideline","search_drug_label","lookup_meddra_code","search_drug_adverse_effects"},
    "signal_detection":            {"search_drug_label","search_drug_adverse_effects","search_drug_class_safety","search_faers_signal","search_drug_interactions","search_pv_guideline"},
    "signal_validation":           {"search_drug_label","search_drug_adverse_effects","search_faers_signal","search_pv_guideline","lookup_drug_pharmacology","search_drug_class_safety","search_drug_interactions"},
    "meddra_coding":               {"lookup_meddra_code","search_pv_guideline"},
    "case_narrative":              {"search_drug_label","search_drug_adverse_effects","lookup_meddra_code"},
    "emerging_risk":               {"search_drug_adverse_effects","search_drug_label","search_drug_class_safety","search_faers_signal","search_pv_guideline"},
    "dili_assessment":             {"search_drug_adverse_effects","search_drug_label","search_pv_guideline"},
    "followup_assessment":         {"search_drug_label","search_pv_guideline","search_drug_adverse_effects"},
    "case_validity":               {"search_pv_guideline"},
    "risk_characterization":       {"search_drug_adverse_effects","search_drug_label","search_drug_class_safety","search_drug_interactions","lookup_drug_pharmacology","search_faers_signal"},
    "pregnancy_safety":            {"search_drug_label"},
    "pediatric_assessment":        {"search_drug_label","search_drug_adverse_effects","search_pv_guideline"},
    "medication_error":            {"search_drug_label","search_pv_guideline","search_drug_adverse_effects","search_clinical_guideline"},
}

# Faithfulness HARD CONSTRAINT threshold — clip total reward to 0 if violated
FAITHFULNESS_CLIP_THRESHOLD = 0.9

# ---------- Token utilities (tiny, no NLTK / no model) ---------------------

_STOPWORDS = frozenset(
    "the a an of and or to in for on with as by is was are be been being this that "
    "these those it its which who whom whose what when where why how do does did "
    "have has had not no nor more most less few some any all both each every other "
    "such only own same so than too very can will just don should now from at into "
    "about against between through during before after above below up down out off "
    "over under again further then once evidence evidences".split()
)

# "Generic" tokens that drag Query Specificity down
_GENERIC_QUERY_TOKENS = frozenset(
    "drug drugs medicine medication safety guideline guidelines guidance general "
    "info information overview summary review pv pharmacovigilance update".split()
)


def _tokenize(s: str) -> set[str]:
    if not s:
        return set()
    toks = re.findall(r"[a-z0-9]+", s.lower())
    return set(t for t in toks if t not in _STOPWORDS and len(t) > 2)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# ---------- Citation parsing -----------------------------------------------

# Match ref_id="X" attribute inside an <item> tag (typical format:
#   <evidence><item ref_id="L1" source="drug_label"/></evidence>
# Also tolerates ref_id on the evidence tag itself (older variant).
_REF_RE = re.compile(r'ref_id\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_REASONING_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
# Match retrieved ref_ids in evidence_text. Eg "[L1] (drug_label) ..." / "[G3] (guideline) ..."
_RETRIEVED_REF_RE = re.compile(r"\[([A-Z][A-Za-z0-9_:.]*)\]")


def parse_cited_refs(full_trace: str) -> list[str]:
    """Return list of ref_ids cited in <evidence ref_id="X"/> tags throughout the trace.

    6/1 fix: filter literal "..." placeholder. The instruction template injected
    between turns says: "use <evidence><item ref_id=\"...\"/> </evidence>", and
    this template echoes into the multi-turn dump's output. Without this filter,
    every trace counted ~2 "..." as cited refs (never in retrieved pool → faith
    artificially dropped from real 0.98 to displayed 0.50).
    """
    refs = _REF_RE.findall(full_trace or "")
    return [r for r in refs if r != "..."]


def parse_retrieved_refs(tool_calls: list[dict]) -> set[str]:
    """Union of all ref_ids that appeared in any tool_call's evidence_text."""
    seen: set[str] = set()
    for tc in tool_calls or []:
        ev = tc.get("evidence_text", "") or ""
        for m in _RETRIEVED_REF_RE.finditer(ev):
            seen.add(m.group(1))
    return seen


def retrieved_ref_pool(trace: dict) -> set[str]:
    """All refs that are available to cite.

    Tool text is the canonical source, but structured adapters can also pass
    evidence_by_ref / evidence_graph_by_ref for refs whose text is rendered as
    graph edges rather than "[K1]" item markers.
    """
    refs = set(parse_retrieved_refs(trace.get("tool_calls", []) or []))
    refs.update((trace.get("evidence_by_ref") or {}).keys())
    refs.update((trace.get("evidence_graph_by_ref") or {}).keys())
    return {str(r) for r in refs if r}


def parse_reasoning_blocks(full_trace: str) -> list[str]:
    return [m.strip() for m in _REASONING_RE.findall(full_trace or "")]


# ---------- Reward components ----------------------------------------------

def reward_correctness(trace: dict) -> float:
    """1.0 if final answer matches correct_answer letter, else 0."""
    p = (trace.get("predicted") or "").strip().upper()
    c = (trace.get("correct_answer") or "").strip().upper()
    return 1.0 if p and p == c else 0.0


def reward_faithfulness(trace: dict) -> tuple[float, dict]:
    """Fraction of cited ref_ids that ACTUALLY exist in the retrieved evidence pool.
    Identical formula to the faithfulness dimension of the grounding evaluation.

    Returns (score in [0,1], diagnostic dict).

    Uses trace["blocks"] (parsed per turn by the agent loop) filtered
    to type=="evidence", extracting refs from the .items[] of each block.
    Previously used parse_cited_refs(full_trace) which regex'd the multi-turn
    concatenated text including instruction template echo ("<item ref_id=\"...\"/>")
    → ~50% of "cited" refs were literal "..." from instruction → faith bias 0.50
       when real faith was 0.98. Same class of bug as the old coherence regex.

    Legacy fallback: if blocks missing, fall back to parse_cited_refs (with the
    "..." filter in parse_cited_refs).
    """
    tool_calls = trace.get("tool_calls", []) or []
    blocks = trace.get("blocks", None)
    cited: list[str] = []
    if blocks is not None:
        # New path: only count refs inside <evidence> blocks model emitted
        for b in blocks:
            if isinstance(b, dict) and b.get("type") == "evidence":
                for it in b.get("items", []) or []:
                    rid = it.get("ref_id", "")
                    if rid and rid != "...":
                        cited.append(rid)
    else:
        # Legacy fallback (regex on full_trace, with "..." filter)
        full_trace = trace.get("full_trace", "") or ""
        cited = parse_cited_refs(full_trace)

    retrieved = retrieved_ref_pool(trace)
    if not cited:
        # Citation faithfulness is undefined without citations. Returning partial
        # credit here made omission strictly better than emitting a bad citation.
        return 0.0, {"n_cited": 0, "n_faithful": 0, "no_citation": True}
    n_faithful = sum(1 for rid in cited if rid in retrieved)
    return n_faithful / len(cited), {
        "n_cited": len(cited),
        "n_faithful": n_faithful,
        "n_dangling": len(cited) - n_faithful,
    }


def _token_f1(r_toks: set, e_toks: set) -> float:
    """Token-level F1 between reasoning and evidence token sets.

    F1 balances precision (anti-hallucinate: model's tokens should be in evidence)
    and recall (anti-shallow: reasoning should use evidence's key tokens).
    More balanced than Jaccard (which over-penalizes large unions).
    """
    if not r_toks or not e_toks:
        return 0.0
    inter = len(r_toks & e_toks)
    if inter == 0:
        return 0.0
    p = inter / len(r_toks)
    r = inter / len(e_toks)
    return 2 * p * r / (p + r)


# ---------- Grounding helpers ----------------------------------------------
# A step earns grounding credit only for the model's own words. copy_credit falls
# towards zero as a step's n-gram overlap with the retrieved evidence rises, so a
# step that restates a record verbatim is not scored as having reasoned from it.
def _ngrams(text: str, n: int = 5) -> set:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return set(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def _evidence_corpus_ngrams(trace: dict) -> set:
    """Union of 5-grams over ALL retrieved evidence text the model actually saw
    (evidence_by_ref values + tool_calls[].evidence_text + retrieved_evidence[])."""
    parts: list[str] = []
    eb = trace.get("evidence_by_ref") or {}
    if isinstance(eb, dict):
        parts.extend(str(v) for v in eb.values())
    for tc in trace.get("tool_calls", []) or []:
        parts.append(str(tc.get("evidence_text", "") or ""))
    for rev in trace.get("retrieved_evidence", []) or []:
        if isinstance(rev, dict):
            parts.append(str(rev.get("evidence_text", "") or ""))
    ng: set = set()
    for p in parts:
        ng |= _ngrams(p)
    return ng


def _copy_ratio(reasoning_text: str, evidence_ngrams: set) -> float:
    """Fraction of a reasoning step's 5-grams that appear verbatim in retrieved evidence."""
    g = _ngrams(reasoning_text)
    if not g or not evidence_ngrams:
        return 0.0
    return len(g & evidence_ngrams) / len(g)


def _copy_credit(cr: float, lo: float = 0.3, hi: float = 0.5) -> float:
    """1.0 when a step is in the model's own words (copy ratio below lo), 0.0 when
    it is a verbatim restatement of the evidence (above hi), a linear ramp
    between."""
    if cr <= lo:
        return 1.0
    if cr >= hi:
        return 0.0
    return (hi - cr) / (hi - lo)


def reward_coherence(trace: dict) -> tuple[float, dict]:
    """2-layer coherence: Token F1 (Layer 1, anchor) + NLI net (Layer 2, verifier).

    Per-pair score = 0.3 × F1(reasoning, cited_evidence) + 0.7 × NLI_net
        F1       = token-level F1 (precision + recall balanced); easy to game
                   by copy-pasting evidence tokens into reasoning, so weighted LOW
        NLI_net  = max(0, entailment_prob - contradiction_prob); semantic verifier,
                   captures real "does reasoning follow from evidence", weighted HIGH

    Aggregation: mean across non-empty pairs.

    Notes:
      - Use the agent loop's pre-parsed reasoning_cite_pairs (per-turn parsing, no
        cross-turn span bug from regex on multi-turn solution_str).
      - Switch from Jaccard to F1 (balance precision + recall).
      - Add NLI layer via http://NLI_SERVER_URL/verify for semantic entailment.
      - Graceful fallback: NLI server unreachable → use F1 alone (still get half
        the signal). Surface nli_fell_back to diagnostics.
    """
    pairs = trace.get("reasoning_cite_pairs", None)
    tool_calls = trace.get("tool_calls", []) or []

    # Prefer pre-built evidence_by_ref from schema adapter (per-ref segment lookup,
    # parsed from the [L1]/[G1]/[K1] markers in the loop's evidence_text).
    # Fallback: build from tool_calls[i].ref_id (legacy path, usually empty).
    evidence_by_ref: dict[str, str] = dict(trace.get("evidence_by_ref", {}) or {})
    all_evidence_text_parts: list[str] = []
    for tc in tool_calls:
        ev_text = (tc.get("evidence_text", "") or "")[:2000]
        rid = tc.get("ref_id", "")
        if rid and rid not in evidence_by_ref:
            evidence_by_ref[rid] = ev_text
        if ev_text:
            all_evidence_text_parts.append(ev_text)
    all_evidence_text = " ".join(all_evidence_text_parts)[:2000]
    all_evidence_toks = _tokenize(all_evidence_text)

    # Grounding relevance gate (env-guarded; REL_TARGET<=0 → fully disabled, identical
    # to legacy). Gates each pair's coherence by how ON-TOPIC its cited evidence is
    # (jaccard vs question). Stops "ground in off-topic evidence" reward-farming
    # (adr_type: cite-pairs doubled but acc flat because evidence was off-topic).
    # NOT answer-aware — relevance only; correctness stays the job of reward_correctness.
    _REL_TARGET = float(os.getenv("PVIGIL_REL_TARGET", "0.0"))
    _REL_FLOOR = float(os.getenv("PVIGIL_REL_FLOOR", "0.2"))
    # Cross-encoder relevance has a different scale than jaccard; separate target
    # (sigmoid scores cluster ~0.5-0.9 for relevant vs ~0.1-0.4 for off-topic).
    _REL_TARGET_XENC = float(os.getenv("PVIGIL_REL_TARGET_XENC", "0.4"))
    _gate_on = _REL_TARGET > 0
    _question = trace.get("question", "") or ""
    _q_toks = _tokenize(_question) if _gate_on else set()

    if pairs is None:
        # Legacy caller path — fall back to old regex-on-full_trace behavior to
        # avoid crashing. Production always passes pairs (even empty).
        full_trace = trace.get("full_trace", "") or ""
        blocks = parse_reasoning_blocks(full_trace)
        if not blocks or not all_evidence_toks:
            return 0.0, {"n_blocks": len(blocks), "fallback": "legacy"}
        scores = [_token_f1(_tokenize(b), all_evidence_toks) for b in blocks]
        return sum(scores) / max(len(scores), 1), {
            "n_blocks": len(blocks), "fallback": "legacy_regex",
        }

    if len(pairs) == 0:
        return 0.0, {"n_pairs": 0, "no_closed_reasoning": True}
    if not all_evidence_toks:
        return 0.0, {"n_pairs": len(pairs), "no_evidence": True}

    # ── Pass 1: gather F1 + collect NLI inputs ──
    nli_inputs: list = []
    pair_data: list = []  # (f1_score, nli_idx, rel)  rel = on-topic relevance for the gate
    for p in pairs:
        r_text = (p.get("reasoning_text", "") or "").strip()
        if not r_text:
            continue
        r_toks = _tokenize(r_text)
        if not r_toks:
            continue
        refs = p.get("ref_ids", []) or []
        cited_text_parts = [evidence_by_ref.get(rid, "") for rid in refs if rid in evidence_by_ref]
        cited_text = " ".join(cited_text_parts)[:2000]
        if cited_text:
            ev_toks = _tokenize(cited_text)
            premise_text = cited_text
        else:
            # Production traces have explicit reasoning/citation pairs. An
            # uncited or dangling step must not inherit support from unrelated
            # evidence retrieved elsewhere in the trajectory.
            ev_toks = set()
            premise_text = ""
        f1 = _token_f1(r_toks, ev_toks)
        # on-topic relevance of THIS cite's evidence vs question (gate input).
        # rel_jac = lexical fallback; cited_text kept for semantic relevance below.
        rel_jac = _jaccard(_q_toks, ev_toks) if _q_toks else 1.0
        # NLI: premise=evidence, hypothesis=reasoning claim
        nli_idx = None
        if premise_text:
            nli_inputs.append((premise_text[:1024], r_text[:512]))
            nli_idx = len(nli_inputs) - 1
        pair_data.append((f1, nli_idx, rel_jac, premise_text[:1024]))

    if not pair_data:
        return 0.0, {"n_pairs": len(pairs), "all_empty": True}

    # ── Pass 2: batch NLI call ──
    nli_results, nli_fell_back = _nli_batch_call(nli_inputs)

    # ── Pass 2.5: semantic relevance for the gate (cross-encoder; jaccard fallback) ──
    _rel_sem = None
    if _gate_on:
        _rel_sem = _relevance_batch_call([[_question, pd[3]] for pd in pair_data])

    # ── Pass 3: combine per-pair ──
    final_scores = []
    f1_sum, nli_sum = 0.0, 0.0
    for _pi, (f1, idx, rel_jac, _ptext) in enumerate(pair_data):
        # relevance gate: on-topic→≈1, off-topic→≈REL_FLOOR. REL_TARGET<=0 → gate=1 (legacy).
        if not _gate_on:
            rel_gate = 1.0
        elif _rel_sem is not None:
            rel_gate = max(_REL_FLOOR, min(1.0, _rel_sem[_pi] / _REL_TARGET_XENC))
        else:
            rel_gate = max(_REL_FLOOR, min(1.0, rel_jac / _REL_TARGET))
        f1_sum += f1
        if idx is None:
            final_scores.append(0.0)
        elif nli_fell_back or idx >= len(nli_results):
            # NLI failed — use F1 alone (preserve signal, don't halve to 0.3*F1)
            final_scores.append(rel_gate * f1)
        else:
            entail = nli_results[idx]["entailment_prob"]
            contradict = nli_results[idx]["contradiction_prob"]
            nli_net = max(0.0, entail - contradict)
            nli_sum += nli_net
            # NLI primary (0.7), F1 anchor (0.3) — see docstring rationale
            final_scores.append(rel_gate * (0.3 * f1 + 0.7 * nli_net))

    mean_score = sum(final_scores) / len(final_scores)
    n = len(pair_data)
    return mean_score, {
        "n_pairs": len(pairs),
        "n_scored": n,
        "mean_f1": f1_sum / n,
        "mean_nli_net": (nli_sum / n) if not nli_fell_back else None,
        "nli_fell_back": nli_fell_back,
    }


def reward_stepwise_groundedness(trace: dict) -> tuple[float, dict]:
    """Reward grounding at the reasoning-step level.

    Unlike reward_coherence, this does NOT fall back to the union of all evidence.
    Each reasoning step must cite existing refs, and the cited evidence must support
    that step. This directly targets the failure mode where the model states fewer
    grounded steps or leaves steps uncited to preserve a high global score.
    """
    pairs = trace.get("reasoning_cite_pairs", None)
    if pairs is None:
        return 0.0, {"n_pairs": 0, "missing_pairs": True}
    if len(pairs) == 0:
        return 0.0, {"n_pairs": 0, "no_closed_reasoning": True}

    evidence_by_ref: dict[str, str] = dict(trace.get("evidence_by_ref", {}) or {})
    if not evidence_by_ref:
        for tc in trace.get("tool_calls", []) or []:
            ev_text = (tc.get("evidence_text", "") or "")[:2000]
            for rid in _RETRIEVED_REF_RE.findall(ev_text):
                evidence_by_ref.setdefault(rid, ev_text)

    # 5-gram corpus of all evidence the model saw, for copy_credit: a step that
    # restates it verbatim earns no grounding credit.
    evidence_ngrams = _evidence_corpus_ngrams(trace)
    nli_inputs: list[tuple[str, str]] = []
    step_rows: list[dict] = []
    for p in pairs:
        reasoning_text = (p.get("reasoning_text", "") or "").strip()
        ref_ids = [rid for rid in (p.get("ref_ids", []) or []) if rid]
        retrieved_texts = [evidence_by_ref.get(rid, "") for rid in ref_ids if evidence_by_ref.get(rid, "")]
        faithful = (sum(1 for rid in ref_ids if rid in evidence_by_ref) / len(ref_ids)) if ref_ids else 0.0
        _cr = _copy_ratio(reasoning_text, evidence_ngrams)
        row = {
            "has_reasoning": bool(reasoning_text),
            "has_citation": bool(ref_ids),
            "faithful": faithful,
            "support_f1": 0.0,
            "nli_idx": None,
            "copy_ratio": _cr,
            "copy_credit": _copy_credit(_cr),
        }
        if reasoning_text and retrieved_texts:
            # Per-source NLI instead of concatenate-then-truncate.
            # Old path joined every cited source into one string, sliced it to 2000 chars,
            # then fed only the first 1024 to the NLI model. With ~3.3 cited sources per
            # step the supporting passage often sat past the cut, so the step scored as
            # "unsupported" -- i.e. citing MORE sources mechanically lowered the score.
            # Now each source is scored on its own and we take the best: a step is
            # supported if ANY cited source entails it, and breadth is never penalised.
            _per_src = os.getenv("PVIGIL_REWARD_SPLIT_FAITHFULNESS", "0") == "1"
            _src_chars = int(os.getenv("PVIGIL_NLI_SRC_CHARS", "1024"))
            evidence_text = " ".join(retrieved_texts)[:2000]
            row["support_f1"] = _token_f1(_tokenize(reasoning_text), _tokenize(evidence_text))
            if _per_src:
                row["nli_idx"] = []
                for _t in retrieved_texts[: int(os.getenv("PVIGIL_NLI_MAX_SRC", "6"))]:
                    nli_inputs.append((_t[:_src_chars], reasoning_text[:512]))
                    row["nli_idx"].append(len(nli_inputs) - 1)
            else:
                nli_inputs.append((evidence_text[:1024], reasoning_text[:512]))
                row["nli_idx"] = len(nli_inputs) - 1
        step_rows.append(row)

    nli_results, nli_fell_back = _nli_batch_call(nli_inputs)
    step_scores: list[float] = []
    n_cited = n_supported = n_faithful = 0
    support_threshold = float(os.getenv("PVIGIL_SUPPORT_THRESHOLD", "0.25"))
    for row in step_rows:
        if not row["has_reasoning"]:
            continue
        if row["has_citation"]:
            n_cited += 1
        if row["faithful"] >= 0.999:
            n_faithful += 1
        _idx = row["nli_idx"]
        if _idx is None or (isinstance(_idx, list) and not _idx):
            support = 0.0
        elif nli_fell_back:
            support = row["support_f1"]
        elif isinstance(_idx, list):
            # per-source, MEAN (not max): the requirement is "EVERY citation supports the
            # reasoning it is attached to". max() would make junk citations free -- cite
            # five irrelevant sources plus one good one and still score 1.0, which is the
            # citation-stuffing behaviour we are trying to remove. mean() charges for every
            # source that does not support. Cost: a step whose support genuinely comes from
            # combining two sources scores partial on each; breadth is rewarded separately
            # by cited_tool_diversity, so it does not need to be smuggled in here.
            _nets = [
                max(0.0, nli_results[i]["entailment_prob"] - nli_results[i]["contradiction_prob"])
                for i in _idx if i < len(nli_results)
            ]
            support = 0.25 * row["support_f1"] + 0.75 * (sum(_nets) / len(_nets) if _nets else 0.0)
        elif _idx >= len(nli_results):
            support = row["support_f1"]
        else:
            nli = nli_results[_idx]
            nli_net = max(0.0, nli["entailment_prob"] - nli["contradiction_prob"])
            support = 0.25 * row["support_f1"] + 0.75 * nli_net
        if support >= support_threshold:
            n_supported += 1
        # Multiplicative gate: a missing citation, a dangling ref, or a verbatim
        # restatement of the evidence (copy_credit -> 0) collapses the step's score.
        # `faithful` is dropped from the per-step product. A fabricated ref is
        # ALREADY punished twice -- it contributes no text to evidence_text (so `support`
        # is computed only from real evidence), and faithfulness is scored separately as
        # its own additive component. Multiplying here was a third charge for one defect,
        # and it discounted a step whose real refs fully supported it just because one
        # extra ref was bad. Semantics become: "cited, actually supported, not pasted".
        if os.getenv("PVIGIL_REWARD_SPLIT_FAITHFULNESS", "0") == "1":
            step_scores.append(
                (1.0 if row["has_citation"] else 0.0)
                * support * row["copy_credit"]
            )
        else:
            step_scores.append(
                (1.0 if row["has_citation"] else 0.0)
                * row["faithful"] * support * row["copy_credit"]
            )

    _copy_ratios = [r["copy_ratio"] for r in step_rows if r["has_reasoning"]]
    return _safe_mean(step_scores), {
        "n_pairs": len(pairs),
        "n_cited_pairs": n_cited,
        "n_faithful_pairs": n_faithful,
        "n_supported_pairs": n_supported,
        "nli_fell_back": nli_fell_back,
        "support_threshold": support_threshold,
        # Telemetry: how much of each step restates its evidence.
        "mean_copy_ratio": _safe_mean(_copy_ratios),
        "frac_verbatim_steps": (sum(1 for c in _copy_ratios if c >= 0.8) / len(_copy_ratios)) if _copy_ratios else 0.0,
        "mean_copy_credit": _safe_mean([r["copy_credit"] for r in step_rows if r["has_reasoning"]]),
    }


def _blocks_of_type(trace: dict, block_type: str) -> list[dict]:
    return [
        b for b in (trace.get("blocks") or [])
        if isinstance(b, dict) and b.get("type") == block_type
    ]


def _ref_first_tool_index(trace: dict) -> dict[str, int]:
    """Map ref_id to the earliest tool_call index that produced it."""
    out: dict[str, int] = {}
    for idx, tc in enumerate(trace.get("tool_calls", []) or []):
        ev_text = (tc.get("evidence_text", "") or "")[:20000]
        for rid in _RETRIEVED_REF_RE.findall(ev_text):
            out.setdefault(rid, idx)
    return out


def _positioned_reasoning_cite_pairs(trace: dict) -> list[dict]:
    """Return reasoning/evidence pairs with start offsets when blocks are available."""
    pairs = trace.get("reasoning_cite_pairs", None)
    if not pairs:
        return []
    if any("reasoning_order" in p or "evidence_order" in p for p in pairs):
        return list(pairs)

    blocks = trace.get("blocks") or []
    if not blocks:
        return list(pairs)

    positioned: list[dict] = []
    reasoning_queue: list[dict] = []
    pair_iter = iter(pairs)
    for block_order, b in enumerate(blocks):
        if not isinstance(b, dict):
            continue
        if b.get("type") == "reasoning":
            rb = dict(b)
            rb["_block_order"] = block_order
            reasoning_queue.append(rb)
        elif b.get("type") == "evidence" and reasoning_queue:
            r_block = reasoning_queue.pop(0)
            try:
                p = dict(next(pair_iter))
            except StopIteration:
                break
            p.setdefault("reasoning_start", r_block.get("start"))
            p.setdefault("evidence_start", b.get("start"))
            p.setdefault("reasoning_order", r_block.get("_block_order"))
            p.setdefault("evidence_order", block_order)
            positioned.append(p)
    for p in pair_iter:
        positioned.append(dict(p))
    return positioned


def _block_order_positions(trace: dict, block_type: str) -> list[int]:
    return [
        i for i, b in enumerate(trace.get("blocks") or [])
        if isinstance(b, dict) and b.get("type") == block_type
    ]


def reward_process_verification(
    trace: dict,
    stepwise_score: Optional[float] = None,
    stepwise_diag: Optional[dict] = None,
) -> tuple[float, dict]:
    """Verify the high-level process: tool call → cited grounded reasoning → answer.

    This is intentionally structural and citation-conditioned. It complements
    evidence_utilization, which decides whether useful retrieved evidence was covered.
    """
    pairs = _positioned_reasoning_cite_pairs(trace)
    if not pairs:
        return 0.0, {"n_pairs": 0, "no_reasoning_pairs": True}

    tool_orders = _block_order_positions(trace, "tool_call") or _block_order_positions(trace, "search")
    answer_orders = _block_order_positions(trace, "answer")
    answer_order = min(answer_orders) if answer_orders else None
    ref_first_tool = _ref_first_tool_index(trace)

    # Reuse the semantic/lexical support test rather than inventing another support signal.
    # compute_reward passes precomputed values to avoid doubling NLI verifier calls.
    if stepwise_score is None or stepwise_diag is None:
        sg, sg_d = reward_stepwise_groundedness({**trace, "reasoning_cite_pairs": pairs})
    else:
        sg, sg_d = float(stepwise_score), dict(stepwise_diag)
    n_supported = int(sg_d.get("n_supported_pairs", 0) or 0)
    n_cited_pairs = int(sg_d.get("n_cited_pairs", 0) or 0)
    n_faithful_pairs = int(sg_d.get("n_faithful_pairs", 0) or 0)

    min_steps = int(float(os.getenv("PVIGIL_MIN_GROUNDED_STEPS", "2")))
    min_steps = max(1, min_steps)
    grounded_step_gate = min(1.0, n_supported / min_steps)

    temporal_checks = 0
    temporal_valid = 0
    answer_order_valid = bool(answer_order is None)
    if answer_order is not None:
        answer_order_valid = any(
            p.get("evidence_order") is not None
            and p.get("evidence_order") < answer_order
            and p.get("ref_ids")
            for p in pairs
        )

    for p in pairs:
        ref_ids = [rid for rid in (p.get("ref_ids", []) or []) if rid]
        if not ref_ids:
            continue
        evidence_order = p.get("evidence_order")
        if isinstance(evidence_order, int) and tool_orders:
            n_prior_tools = sum(1 for order in tool_orders if order < evidence_order)
            for rid in ref_ids:
                temporal_checks += 1
                first_idx = ref_first_tool.get(rid)
                if first_idx is not None and first_idx < n_prior_tools:
                    temporal_valid += 1
        else:
            # If offsets are unavailable, fall back to existence in retrieved evidence.
            for rid in ref_ids:
                temporal_checks += 1
                if rid in ref_first_tool or rid in (trace.get("evidence_by_ref") or {}):
                    temporal_valid += 1

    temporal_validity = temporal_valid / temporal_checks if temporal_checks else 0.0
    citation_pair_ratio = n_cited_pairs / len(pairs) if pairs else 0.0
    faithful_pair_ratio = n_faithful_pairs / len(pairs) if pairs else 0.0
    answer_gate = 1.0 if answer_order_valid else 0.0
    temporal_violation = (1.0 - temporal_validity) if temporal_checks else 1.0
    answer_violation = 0.0 if answer_order_valid else 1.0
    no_cited_reasoning_violation = 1.0 if n_cited_pairs == 0 else 0.0
    # Keep the two ordering checks (evidence must be retrieved before it
    # is cited; the answer must come after evidence) but drop no_cited_reasoning from the
    # max -- a trace with no cited reasoning already scores 0 on stepwise_groundedness via
    # the has_citation gate, so charging it again here was double counting.
    if os.getenv("PVIGIL_REWARD_SPLIT_FAITHFULNESS", "0") == "1":
        violation_penalty = max(temporal_violation, answer_violation)
    else:
        violation_penalty = max(temporal_violation, answer_violation, no_cited_reasoning_violation)

    # This slot is a positive structure score, not a second copy of step support.
    #   temporal_validity  - every cited ref was retrieved by an EARLIER tool call
    #                        (i.e. reasoning is backed by evidence that already exists)
    #   answer_gate        - the answer comes after the evidence, not before
    #   grounded_step_gate - at least PVIGIL_MIN_GROUNDED_STEPS supported steps
    # Multiplying by sg (old behaviour) made this a duplicate of stepwise_groundedness;
    # scored on its own it is an independent axis and can be rewarded instead of punished,
    # which lets beta_process_violation_add go to 0 (no more double charge).
    if os.getenv("PVIGIL_REWARD_SPLIT_FAITHFULNESS", "0") == "1":
        score = temporal_validity * grounded_step_gate * answer_gate
    else:
        score = sg * temporal_validity * grounded_step_gate * answer_gate
    return score, {
        "n_pairs": len(pairs),
        "n_cited_pairs": n_cited_pairs,
        "n_faithful_pairs": n_faithful_pairs,
        "n_supported_pairs": n_supported,
        "min_grounded_steps": min_steps,
        "grounded_step_gate": round(grounded_step_gate, 3),
        "citation_pair_ratio": round(citation_pair_ratio, 3),
        "faithful_pair_ratio": round(faithful_pair_ratio, 3),
        "temporal_validity": round(temporal_validity, 3),
        "temporal_checks": temporal_checks,
        "answer_order_valid": answer_order_valid,
        "violation_penalty": round(violation_penalty, 3),
        "stepwise_groundedness": round(sg, 3),
    }


def _extract_entities_from_question(question: str) -> set[str]:
    """Rule-based entity extraction from a PV case question.

    Heuristic: capitalized multi-word phrases + drug-like tokens (ending in
    common suffixes -ol, -in, -ide, -azole, etc.) + 4+ char capitalized
    standalone tokens. Cheap and good enough for the reward signal.
    """
    if not question:
        return set()
    ents: set[str] = set()
    # Capitalized 4+ letter standalone words (likely drug or proper noun)
    for m in re.finditer(r"\b([A-Z][a-z]{3,})\b", question):
        w = m.group(1).lower()
        if w not in _STOPWORDS:
            ents.add(w)
    # Common drug-suffix tokens
    for m in re.finditer(r"\b([a-z]{4,}(?:ol|in|ide|azole|cillin|pril|sartan|statin|mab|nib))\b", question.lower()):
        ents.add(m.group(1))
    return ents


def reward_query_quality(trace: dict) -> tuple[float, dict]:
    """Per-tool_call rule-based scoring of query quality.

    Combines 3 sub-scores into one mean per-trace number:
      - entity_overlap: jaccard(query_tokens, question_entities)
      - specificity:    1 - jaccard(query_tokens, GENERIC_QUERY_TOKENS)
      - length_bonus:   small term encouraging "not too short" (3+ content tokens)

    Note: the strategy mentions evidence_recall (rerank score), but that's only
    available if the retriever exposes it; we use length+specificity as a robust
    proxy here. If you have access to per-call rerank scores, fold them in.
    """
    tool_calls = trace.get("tool_calls", []) or []
    if not tool_calls:
        return 0.0, {"n_tool_calls": 0}
    question = trace.get("question") or trace.get("question_stem") or ""
    q_ents = _extract_entities_from_question(question)
    query_strs: list[str] = []
    for tc in tool_calls:
        args = tc.get("args") or {}
        if args.get("query"):
            query_strs.append(str(args["query"]))
        else:
            parts = [str(args.get(k)) for k in ("drug", "concomitant_drug", "event", "term", "section") if args.get(k)]
            query_strs.append(" ".join(parts))
    # Semantic qq: cross-encoder(query, question) — rewards on-task queries (approach 1).
    sem = _relevance_batch_call([[qs, question] for qs in query_strs]) if question else None
    if sem is not None:
        return sum(sem)/len(sem), {"n_tool_calls": len(sem), "mean_score": round(sum(sem)/len(sem), 3), "method": "xenc"}
    # Fallback: rule-based (entity_overlap + specificity + length).
    scores = []
    for query_str in query_strs:
        q_toks = _tokenize(query_str)
        entity_overlap = _jaccard(q_toks, q_ents) if q_ents else 0.0
        specificity = 1.0 - _jaccard(q_toks, _GENERIC_QUERY_TOKENS)
        length_bonus = min(1.0, len(q_toks) / 4.0)
        scores.append(0.4 * entity_overlap + 0.4 * specificity + 0.2 * length_bonus)
    mean_score = sum(scores) / len(scores)
    return mean_score, {"n_tool_calls": len(tool_calls), "mean_score": round(mean_score, 3), "method": "rule"}


def reward_tool_diversity(trace: dict) -> tuple[float, dict]:
    """Encourage using multiple distinct tools across turns.

    score = unique_tools_used / min(num_tool_calls, 4)  clamped to [0,1]
    A trace calling 4 different tools = 1.0; calling search_pv_guideline 4x = 0.25.
    """
    tool_calls = trace.get("tool_calls", []) or []
    if not tool_calls:
        return 0.0, {"n_tool_calls": 0}
    tools_used = [tc.get("tool") for tc in tool_calls if tc.get("tool")]
    unique = len(set(tools_used))
    n_calls = len(tools_used)
    # If only 1 call, max possible unique = 1 → score = 1 (not penalized for being concise).
    # If 4+ calls, expect at least 2-3 unique tools.
    expected_unique = min(n_calls, 4)
    score = unique / expected_unique if expected_unique > 0 else 0.0
    return min(1.0, score), {"n_calls": n_calls, "unique": unique, "score": round(score, 3)}


def reward_cited_tool_diversity(trace: dict) -> tuple[float, dict]:
    """Diversity of evidence SOURCES actually CITED. Anti-hacking vs reward_tool_diversity:
    calling a tool without USING (citing) its evidence earns nothing. ref_id prefix encodes
    source: G=guideline, L=label, K=kg, M=meddra, F=faers. Score = distinct cited sources / CAP."""
    CAP = float(os.getenv("PVIGIL_DIVERSITY_CAP", "3"))
    cited: list[str] = []
    for p in (trace.get("reasoning_cite_pairs", []) or []):
        cited.extend(p.get("ref_ids", []) or [])
    if not cited:
        for b in (trace.get("blocks", None) or []):
            if isinstance(b, dict) and b.get("type") == "evidence":
                for it in b.get("items", []) or []:
                    rid = it.get("ref_id", "")
                    if rid and rid != "...":
                        cited.append(rid)
    if not cited:
        return 0.0, {"n_cited": 0}
    prefixes = {str(r).strip()[0].upper() for r in cited if str(r).strip()} & {"G", "L", "K", "M", "F"}
    score = min(1.0, len(prefixes) / CAP) if CAP > 0 else 0.0
    return score, {"n_cited": len(cited), "distinct_sources": sorted(prefixes), "score": round(score, 3)}


def reward_tool_appropriateness(trace: dict, task_id: Optional[str] = None) -> tuple[float, dict]:
    """Per-tool_call check: was the tool from the task's expected/tolerated set?

    score per call: 1.0 if expected, 0.5 if tolerated, 0 if inappropriate.
    Trace score = mean over all tool_calls.
    """
    tool_calls = trace.get("tool_calls", []) or []
    if not tool_calls:
        return 0.0, {"n_calls": 0}
    task_id = task_id or trace.get("task_id", "")
    task_map = TASK_TOOL_MAP.get(task_id, {"expected": set(), "tolerated": set()})
    expected = task_map["expected"]
    tolerated = task_map["tolerated"]
    scores: list[float] = []
    n_expected = n_tolerated = n_inappropriate = 0
    for tc in tool_calls:
        t = tc.get("tool", "")
        if t in expected:
            scores.append(1.0); n_expected += 1
        elif t in tolerated:
            scores.append(0.5); n_tolerated += 1
        else:
            scores.append(0.0); n_inappropriate += 1
    return sum(scores)/len(scores), {
        "n_calls": len(scores),
        "n_expected": n_expected,
        "n_tolerated": n_tolerated,
        "n_inappropriate": n_inappropriate,
        "task_id": task_id,
    }


def reward_tool_match(trace: dict, task_id: Optional[str] = None) -> tuple[float, dict]:
    """Anti-collapse tool reward: RECALL over GPT-5.4's per-task target tool set.

    score = |called_tools ∩ GPT_TARGET_TOOLS[task]| / |GPT_TARGET_TOOLS[task]|

    Unlike reward_tool_appropriateness (per-call precision — a collapsed policy that only
    ever calls a couple of expected tools scores 1.0), this scores COVERAGE of the target
    set, so the reward is only maximized by CALLING the task's distinctive specialist tools
    (search_drug_interactions on DDI, search_faers_signal on signal, lookup_meddra_code on
    coding, lookup_drug_pharmacology on adr/dili). Real mid-range gradient (0, 1/N, 2/N ...).
    Meant to be added UNGATED (not behind the correctness gate) so it can seed specialist-tool
    usage before RL collapses it — only works when started from a not-yet-collapsed ckpt (SFT
    uses 8/9 tools). Tasks with no distinctive tool (target ⊆ collapse trio) are neutral.
    """
    task_id = task_id or trace.get("task_id", "")
    target = GPT_TARGET_TOOLS.get(task_id, set())
    if not target:
        return 0.0, {"target": 0, "neutral": True, "task_id": task_id}
    called = {tc.get("tool", "") for tc in (trace.get("tool_calls", []) or []) if tc.get("tool")}
    hit = len(called & target)
    return hit / len(target), {
        "target": len(target), "hit": hit,
        "missing": sorted(target - called), "task_id": task_id,
    }


def reward_evidence_relevance(trace: dict) -> tuple[float, dict]:
    """Cheap Dim 3d proxy: token-overlap between question and retrieved
    evidence text. Per-tool_call, averaged.

    A high score means the retriever returned evidence covering the
    question's drugs/events. Low = noise.
    """
    tool_calls = trace.get("tool_calls", []) or []
    if not tool_calls:
        return 0.0, {"n_calls": 0}
    question = trace.get("question") or trace.get("question_stem") or ""
    ev_texts = [(tc.get("evidence_text", "") or "")[:1024] for tc in tool_calls]
    # Semantic relevance via cross-encoder (approach 1); fall back to jaccard if the
    # /relevance server is unreachable. Semantic handles synonyms + KG-edge names that
    # lexical jaccard misses.
    sem = _relevance_batch_call([[question, ev] for ev in ev_texts]) if question else None
    if sem is not None:
        return sum(sem)/len(sem), {"n_calls": len(sem), "mean": round(sum(sem)/len(sem), 3), "method": "xenc"}
    q_toks = _tokenize(question)
    if not q_toks:
        return 0.0, {"no_question": True}
    scores = [_jaccard(q_toks, _tokenize(ev)) for ev in ev_texts]
    return sum(scores)/len(scores), {"n_calls": len(scores), "mean": round(sum(scores)/len(scores), 3), "method": "jaccard"}


def reward_evidence_utilization(trace: dict) -> tuple[float, dict]:
    """Reward citing the useful evidence that was actually retrieved.

    Proxy for "use all useful evidence without citation stuffing":
      1. score each retrieved ref's usefulness to the question
      2. compute weighted recall over useful retrieved evidence
      3. compute precision over all cited refs
      4. combine them with F2, emphasizing coverage while penalizing cite-all

    This is citation-conditioned; retrieving relevant evidence but never citing it
    will not earn this reward.
    """
    question = trace.get("question") or trace.get("question_stem") or ""
    if not question:
        # Trace-only mode for user/private benchmarks where question/case text must
        # not be read. Use the model-visible process itself as the relevance target:
        # retrieval queries plus reasoning claims. This cannot know original-task
        # usefulness, but it can detect whether retrieved evidence relevant to the
        # trace's own reasoning/search intent is actually cited.
        query_parts: list[str] = []
        for tc in trace.get("tool_calls", []) or []:
            args = tc.get("args") or tc.get("params") or {}
            if isinstance(args, dict):
                query_parts.extend(str(v) for v in args.values() if isinstance(v, (str, int, float)))
        for p in trace.get("reasoning_cite_pairs", []) or []:
            if isinstance(p, dict) and p.get("reasoning_text"):
                query_parts.append(str(p.get("reasoning_text", "")))
        question = " ".join(query_parts)[:2000]
    evidence_by_ref: dict[str, str] = dict(trace.get("evidence_by_ref", {}) or {})
    if not evidence_by_ref:
        return 0.0, {"n_refs": 0, "no_evidence_by_ref": True}

    cited_refs: set[str] = set()
    for p in (trace.get("reasoning_cite_pairs", []) or []):
        cited_refs.update(rid for rid in (p.get("ref_ids", []) or []) if rid)
    if not cited_refs:
        return 0.0, {"n_refs": len(evidence_by_ref), "n_cited_refs": 0, "no_citations": True}

    ref_items = list(evidence_by_ref.items())
    sem = _relevance_batch_call([[question, ev[:1024]] for _, ev in ref_items]) if question else None
    if sem is None:
        q_toks = _tokenize(question)
        sem = [_jaccard(q_toks, _tokenize(ev)) for _, ev in ref_items]
        method = "jaccard_trace_query" if not (trace.get("question") or trace.get("question_stem")) else "jaccard"
    else:
        method = "xenc_trace_query" if not (trace.get("question") or trace.get("question_stem")) else "xenc"

    # Cross-encoder probabilities and lexical Jaccard have different scales.
    # Thresholding is essential: otherwise every weakly positive result becomes
    # "useful" and the optimum is to cite the entire retrieval set.
    if method == "xenc":
        threshold = float(os.getenv("PVIGIL_UTIL_XENC_THRESHOLD", "0.4"))
    else:
        threshold = float(os.getenv("PVIGIL_UTIL_JACCARD_THRESHOLD", "0.05"))

    usefulness: dict[str, float] = {}
    for (rid, _), rel in zip(ref_items, sem):
        usefulness[rid] = max(0.0, float(rel) - threshold)

    useful_refs = {rid for rid, weight in usefulness.items() if weight > 0.0}
    denom = sum(usefulness.values())
    if denom <= 1e-8:
        return 0.0, {
            "n_refs": len(ref_items),
            "n_cited_refs": len(cited_refs),
            "n_useful_refs": 0,
            "method": method,
            "threshold": threshold,
            "no_useful_evidence": True,
        }

    covered_mass = sum(usefulness[rid] for rid in useful_refs & cited_refs)
    recall = covered_mass / denom
    precision = len(useful_refs & cited_refs) / len(cited_refs)
    beta_sq = 4.0  # F2: missing useful evidence matters more than one extra cite.
    score = (
        (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall)
        if precision > 0.0 and recall > 0.0
        else 0.0
    )
    return score, {
        "n_refs": len(ref_items),
        "n_cited_refs": len(cited_refs),
        "n_useful_refs": len(useful_refs),
        "coverage_recall": round(recall, 3),
        "citation_precision": round(precision, 3),
        "f2": round(score, 3),
        "method": method,
        "threshold": threshold,
    }


def reward_citation_breadth(trace: dict) -> tuple[float, dict]:
    """Reward citation breadth without reading question/case text.

    This closes a remaining hack where a trace cites one valid ref repeatedly
    across many reasoning steps. It is intentionally low-weight and structural:
    support still comes from stepwise_groundedness, and useful coverage still
    comes from evidence_utilization.
    """
    pairs = trace.get("reasoning_cite_pairs", []) or []
    ref_mentions: list[str] = []
    for p in pairs:
        if isinstance(p, dict):
            ref_mentions.extend(rid for rid in (p.get("ref_ids", []) or []) if rid)
    if not ref_mentions:
        return 0.0, {"n_citation_mentions": 0, "no_citations": True}

    evidence_by_ref: dict[str, str] = dict(trace.get("evidence_by_ref", {}) or {})
    retrieved_refs = set(evidence_by_ref)
    if not retrieved_refs:
        retrieved_refs = parse_retrieved_refs(trace.get("tool_calls", []) or [])

    valid_mentions = [rid for rid in ref_mentions if rid in retrieved_refs]
    faithful_mention_ratio = len(valid_mentions) / len(ref_mentions) if ref_mentions else 0.0
    if not valid_mentions:
        return 0.0, {
            "n_citation_mentions": len(ref_mentions),
            "n_valid_citation_mentions": 0,
            "n_unique_cited_refs": 0,
            "n_retrieved_refs": len(retrieved_refs),
            "faithful_mention_ratio": 0.0,
        }

    query_parts: list[str] = []
    for tc in trace.get("tool_calls", []) or []:
        args = tc.get("args") or tc.get("params") or {}
        if isinstance(args, dict):
            query_parts.extend(str(v) for v in args.values() if isinstance(v, (str, int, float)))
    for p in pairs:
        if isinstance(p, dict) and p.get("reasoning_text"):
            query_parts.append(str(p.get("reasoning_text", "")))
    query_toks = _tokenize(" ".join(query_parts))

    relevance_threshold = float(os.getenv("PVIGIL_CITATION_BREADTH_JACCARD_THRESHOLD", "0.05"))
    relevant_cited_refs = set()
    for rid in valid_mentions:
        ev_text = evidence_by_ref.get(rid, "")
        if not ev_text:
            # If only retrieved ref ids are available, treat existence as relevant
            # enough for breadth; faithfulness/process still gate quality.
            relevant_cited_refs.add(rid)
        elif _jaccard(query_toks, _tokenize(ev_text)) >= relevance_threshold:
            relevant_cited_refs.add(rid)
    if not relevant_cited_refs:
        return 0.0, {
            "n_citation_mentions": len(ref_mentions),
            "n_valid_citation_mentions": len(valid_mentions),
            "n_unique_cited_refs": 0,
            "n_retrieved_refs": len(retrieved_refs),
            "faithful_mention_ratio": round(faithful_mention_ratio, 3),
            "no_relevant_cited_refs": True,
        }

    n_reasoning_steps = max(1, len([p for p in pairs if isinstance(p, dict) and p.get("reasoning_text")]))
    cap = int(float(os.getenv("PVIGIL_CITATION_BREADTH_CAP", "3")))
    expected_unique = max(1, min(cap, n_reasoning_steps, len(retrieved_refs) or len(relevant_cited_refs)))
    breadth = min(1.0, len(relevant_cited_refs) / expected_unique)

    counts: dict[str, int] = {}
    for rid in valid_mentions:
        if rid in relevant_cited_refs:
            counts[rid] = counts.get(rid, 0) + 1
    if len(counts) <= 1:
        entropy_norm = 1.0 if expected_unique <= 1 else 0.0
    else:
        import math
        total = sum(counts.values())
        entropy = -sum((c / total) * math.log(c / total) for c in counts.values())
        entropy_norm = entropy / math.log(len(counts))

    score = faithful_mention_ratio * (0.7 * breadth + 0.3 * entropy_norm)
    return score, {
        "n_reasoning_steps": n_reasoning_steps,
        "n_citation_mentions": len(ref_mentions),
        "n_valid_citation_mentions": len(valid_mentions),
        "faithful_mention_ratio": round(faithful_mention_ratio, 3),
        "n_unique_cited_refs": len(relevant_cited_refs),
        "n_retrieved_refs": len(retrieved_refs),
        "expected_unique_refs": expected_unique,
        "breadth": round(breadth, 3),
        "citation_entropy": round(entropy_norm, 3),
    }


_GRAPH_RELATION_TOKENS = frozenset(
    "adverse effect adverse_effect causes cause caused causal causality associated "
    "association relation relationship interaction interacts contraindication "
    "contraindicated treats treatment indication risk factor mechanism metabolizes "
    "pathway increases decreases reports reported signal seriousness label guideline "
    "mentions connects connected linked link edge graph kg".split()
)


def _graph_ref_metadata(trace: dict) -> dict[str, dict]:
    """Build ref_id -> graph/source metadata from explicit fields and tool items."""
    out: dict[str, dict] = {}
    for rid, meta in (trace.get("evidence_graph_by_ref") or {}).items():
        if isinstance(meta, dict):
            out[str(rid)] = dict(meta)
    for tc in trace.get("tool_calls", []) or []:
        for item in tc.get("items", []) or []:
            if not isinstance(item, dict):
                continue
            rid = item.get("ref_id")
            if not rid:
                continue
            dst = out.setdefault(str(rid), {})
            for key in ("source", "node_id", "node_name", "title", "section_id"):
                if item.get(key) and not dst.get(key):
                    dst[key] = item.get(key)
    return out


def _graph_neighbors(evidence_graph: dict) -> tuple[dict[str, set[str]], list[dict]]:
    neighbors: dict[str, set[str]] = {}
    edges = []
    if not isinstance(evidence_graph, dict):
        return neighbors, edges
    for edge in evidence_graph.get("edges", []) or []:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("source") or edge.get("from") or "")
        tgt = str(edge.get("target") or edge.get("to") or "")
        rel = str(edge.get("relation") or edge.get("type") or "")
        if not (src and tgt):
            continue
        edges.append({"source": src, "target": tgt, "relation": rel})
        neighbors.setdefault(src, set()).add(tgt)
        neighbors.setdefault(tgt, set()).add(src)
    return neighbors, edges


def reward_graph_alignment(trace: dict) -> tuple[float, dict]:
    """Reward long thinking that moves along the cited PVAtlas evidence graph.

    This is a low-weight process signal, not a replacement for NLI. A step gets
    graph credit when it cites graph-backed refs and its reasoning mentions either
    a graph relation/source concept or node names from the cited graph metadata.
    Multi-ref steps get additional credit if cited nodes are adjacent in the
    evidence graph.
    """
    pairs = trace.get("reasoning_cite_pairs", []) or []
    if not pairs:
        return 0.0, {"n_pairs": 0, "no_reasoning_pairs": True}

    ref_meta = _graph_ref_metadata(trace)
    evidence_graph = trace.get("evidence_graph") or {}
    neighbors, edges = _graph_neighbors(evidence_graph)
    if not ref_meta and not edges:
        return 0.0, {"n_pairs": len(pairs), "no_graph_metadata": True}

    # Fallback: rendered "[K-edge]" lines carry graph relation text even when
    # structured graph metadata was not preserved.
    rendered_edge_text = " ".join(
        (tc.get("evidence_text", "") or "")
        for tc in trace.get("tool_calls", []) or []
        if "[K-edge]" in (tc.get("evidence_text", "") or "")
    )
    rendered_edge_toks = _tokenize(rendered_edge_text)

    scores: list[float] = []
    n_graph_cited = 0
    n_connected = 0
    n_relation_mentions = 0
    for p in pairs:
        reasoning = str(p.get("reasoning_text", "") or "")
        r_toks = _tokenize(reasoning)
        refs = [str(rid) for rid in (p.get("ref_ids", []) or []) if rid]
        cited_meta = [ref_meta.get(rid, {}) for rid in refs if ref_meta.get(rid)]
        cited_node_ids = [
            str(m.get("node_id") or m.get("id") or "")
            for m in cited_meta
            if m.get("node_id") or m.get("id")
        ]
        graph_sources = {
            str(m.get("source", "")).lower()
            for m in cited_meta
            if m.get("source")
        }
        cites_graph_ref = bool(
            cited_meta
            and (
                any(src in {"kg", "faers", "drug_label", "guideline", "meddra"} for src in graph_sources)
                or cited_node_ids
            )
        )
        if not cites_graph_ref and any(rid.upper().startswith("K") for rid in refs):
            cites_graph_ref = True
        if not cites_graph_ref:
            continue
        n_graph_cited += 1

        names_text = " ".join(
            str(m.get(k, ""))
            for m in cited_meta
            for k in ("node_name", "title", "name")
            if m.get(k)
        )
        name_overlap = _jaccard(r_toks, _tokenize(names_text)) if names_text else 0.0
        relation_overlap = _jaccard(r_toks, _GRAPH_RELATION_TOKENS | rendered_edge_toks)
        if relation_overlap > 0.0:
            n_relation_mentions += 1

        connected = False
        if len(cited_node_ids) >= 2:
            for i, src in enumerate(cited_node_ids):
                for tgt in cited_node_ids[i + 1:]:
                    if tgt in neighbors.get(src, set()):
                        connected = True
                        break
                if connected:
                    break
        elif cited_node_ids:
            connected = bool(neighbors.get(cited_node_ids[0]))
        elif any(rid.upper().startswith("K") for rid in refs) and rendered_edge_toks:
            connected = True
        if connected:
            n_connected += 1

        step_score = 0.45 * min(1.0, relation_overlap * 4.0)
        step_score += 0.35 * min(1.0, name_overlap * 3.0)
        step_score += 0.20 * (1.0 if connected else 0.0)
        scores.append(min(1.0, step_score))

    if not scores:
        return 0.0, {
            "n_pairs": len(pairs),
            "n_graph_cited_pairs": 0,
            "n_graph_edges": len(edges),
        }
    return _safe_mean(scores), {
        "n_pairs": len(pairs),
        "n_graph_cited_pairs": n_graph_cited,
        "n_connected_pairs": n_connected,
        "n_relation_mention_pairs": n_relation_mentions,
        "n_graph_edges": len(edges),
    }


# ---------- think analysis / citation integrity / answer alignment ----------
# Inference markers: a genuine <think> analysis reasons, it doesn't just restate.
_INFER_RE = re.compile(
    r"\b(because|therefore|thus|hence|suggest|suggests|indicat|impl(?:y|ies|ied)|"
    r"consistent|rules?\s+out|ruled\s+out|however|whereas|mechanis|leads?\s+to|"
    r"due\s+to|so\s+that|consequently|which\s+means|point(?:s|ing)?\s+to|likely)\b",
    re.IGNORECASE,
)

# Guideline-org attribution map. Acronyms are matched CASE-SENSITIVE (uppercase, word
# boundary) so "WHO"/"ICH" don't collide with "who"/"which"; full names are matched
# case-insensitively. Keys are the canonical lowercase org used in ref_id "G_<org>_...".
# Covers the KB's ~19 guideline orgs (retriever _ORG_BOOST_PV/_CLINICAL + clinical-only).
_ORG_ALIASES = {
    "cioms": ["council for international organizations of medical sciences"],
    "ich":   ["international council for harmonisation", "international conference on harmonisation"],
    "who":   ["world health organization", "world health organisation", "who-umc", "uppsala monitoring"],
    "fda":   ["food and drug administration", "medwatch"],
    "ema":   ["european medicines agency", "eudravigilance"],
    "mhra":  ["medicines and healthcare products regulatory agency"],
    "tga":   ["therapeutic goods administration"],
    "pmda":  ["pharmaceuticals and medical devices agency"],
    "nmpa":  ["national medical products administration"],
    "nice":  ["national institute for health and care excellence"],
    "nccn":  ["national comprehensive cancer network"],
    "esmo":  ["european society for medical oncology"],
    "uspstf":["preventive services task force"],
    "kdigo": ["kidney disease improving global outcomes"],
    "aafp":  ["american academy of family physicians"],
    "apa":   ["american psychological association", "american psychiatric association"],
    "nih":   ["national institutes of health"],
    "atsdr": ["agency for toxic substances"],
    "anvisa":["agencia nacional de vigilancia"],
}


def _mentioned_orgs(text: str) -> set:
    """Orgs name-dropped in reasoning: acronyms case-sensitive, full names case-insensitive."""
    found: set = set()
    low = (text or "").lower()
    for key, fulls in _ORG_ALIASES.items():
        if re.search(r"\b" + key.upper() + r"\b", text or ""):   # acronym: uppercase only
            found.add(key)
            continue
        if any(f in low for f in fulls):                          # full name: case-insensitive
            found.add(key)
    return found


def _cited_ref_orgs(trace: dict) -> set:
    """Guideline orgs actually cited (from G_<org>_... ref_ids in <evidence> blocks)."""
    orgs: set = set()
    for b in (trace.get("blocks") or []):
        if isinstance(b, dict) and b.get("type") == "evidence":
            for it in b.get("items", []) or []:
                rid = it.get("ref_id", "") or ""
                m = re.match(r"[Gg]_([a-z0-9]+)_", rid)
                if m:
                    orgs.add(m.group(1).lower())
    return orgs


def reward_citation_integrity(trace: dict) -> tuple[float, dict]:
    """Rule-based anti-fake-attribution: every guideline org NAMED in <reasoning> must
    have a cited ref of that org. Catches 'per ICH E2B ...' while citing only CIOMS.
    Returns (score in [0,1] = 1 - violation_rate, diag)."""
    reasoning = " ".join(
        b.get("content", "") for b in (trace.get("blocks") or [])
        if isinstance(b, dict) and b.get("type") == "reasoning"
    )
    mentioned = _mentioned_orgs(reasoning)
    if not mentioned:
        return 1.0, {"n_org_mentions": 0, "n_violations": 0}   # no name-drop = nothing to fake
    cited = _cited_ref_orgs(trace)
    violations = [o for o in mentioned if o not in cited]
    score = 1.0 - len(violations) / len(mentioned)
    return score, {"n_org_mentions": len(mentioned), "n_violations": len(violations),
                   "violation_orgs": violations}


def reward_think_analysis(trace: dict) -> tuple[float, dict]:
    """Score whether <think> holds per-case analysis: not empty, not a restatement
    of the evidence, on topic, and with some inferential structure. The gates are
    copy ratio below 0.3, relevance, and distinctness between blocks."""
    thinks = [b.get("content", "") for b in (trace.get("blocks") or [])
              if isinstance(b, dict) and b.get("type") == "think"]
    if not thinks:
        return 0.0, {"n_think": 0, "frac_empty": 1.0}
    ev_ng = _evidence_corpus_ngrams(trace)
    recorded = " ".join(b.get("content", "") for b in (trace.get("blocks") or [])
                        if isinstance(b, dict) and b.get("type") in ("reasoning", "answer"))
    rec_toks = _tokenize(recorded)
    scores: list[float] = []
    empties = 0
    seen: list[set] = []
    for th in thinks:
        toks = re.findall(r"[a-z0-9]+", (th or "").lower())
        if len(toks) < 15:
            empties += 1
            scores.append(0.0)
            continue
        not_copy = _copy_ratio(th, ev_ng) < 0.3          # analysis, not pasted evidence
        analytical = bool(_INFER_RE.search(th))          # has inferential structure
        relevant = (_jaccard(_tokenize(th), rec_toks) > 0.05) if rec_toks else True  # on-topic
        thg = _ngrams(th)
        dup = any((len(thg & prev) / max(1, len(thg))) > 0.6 for prev in seen)  # not boilerplate
        seen.append(thg)
        scores.append(1.0 if (not_copy and analytical and relevant and not dup) else 0.0)
    # PVIGIL_EMPTY_THINK_SKIP_LAST=1 excludes the final <think> block from
    # frac_empty. Some checkpoints emit an empty one just before the answer as a
    # formatting tic rather than as a failure to reason.
    if os.getenv("PVIGIL_EMPTY_THINK_SKIP_LAST", "0") == "1" and len(thinks) > 1:
        head = thinks[:-1]
        head_empty = sum(1 for th in head
                         if len(re.findall(r"[a-z0-9]+", (th or "").lower())) < 15)
        frac_empty = head_empty / len(head)
    else:
        frac_empty = empties / len(thinks)
    return _safe_mean(scores), {"n_think": len(thinks), "frac_empty": frac_empty}


def reward_answer_alignment(trace: dict) -> tuple[float, dict]:
    """NLI: does the reasoning chain actually ENTAIL the answer's conclusion? Catches
    lucky guesses and reasoning-answer disconnect. Replaces the dropped LLM judge."""
    reasoning = " ".join(
        b.get("content", "") for b in (trace.get("blocks") or [])
        if isinstance(b, dict) and b.get("type") == "reasoning"
    ).strip()
    answer = " ".join(
        b.get("content", "") for b in (trace.get("blocks") or [])
        if isinstance(b, dict) and b.get("type") == "answer"
    ).strip()
    if not reasoning or not answer:
        return 0.0, {"missing": True}
    results, fell_back = _nli_batch_call([(reasoning[:1024], answer[:512])])
    if fell_back or not results:
        return _token_f1(_tokenize(reasoning), _tokenize(answer)), {"fallback": True}
    nli = results[0]
    net = max(0.0, float(nli.get("entailment_prob", 0.0)) - float(nli.get("contradiction_prob", 0.0)))
    return net, {"entail": nli.get("entailment_prob"), "contra": nli.get("contradiction_prob")}


def reward_no_retrieval_penalty(trace: dict, task_id: Optional[str] = None) -> tuple[float, dict]:
    """Penalty (returned as POSITIVE — caller subtracts) if model answers without
    any tool_call AND the task type expects retrieval.

    Returns (penalty in [0,1], diag).
    """
    n_tc = trace.get("num_tool_calls", 0)
    # Tasks where retrieval is essentially mandatory
    requires_retrieval = task_id is None or task_id != "trivia_lookup"  # most PV tasks need retrieval
    if n_tc == 0 and requires_retrieval:
        return 1.0, {"penalty_applied": True, "task_id": task_id}
    return 0.0, {"penalty_applied": False}


# ---------- Composite reward -----------------------------------------------

@dataclass
class RewardBreakdown:
    correctness: float
    faithfulness: float
    coherence: float
    stepwise_groundedness: float
    process_verification: float
    query_quality: float
    tool_diversity: float
    tool_appropriateness: float
    evidence_relevance: float
    evidence_utilization: float
    citation_breadth: float
    graph_alignment: float
    process_violation_penalty: float
    under_grounded_steps_penalty: float
    citation_stuffing_penalty: float
    process_quality_multiplier: float
    no_retrieval_penalty: float
    total: float
    faithfulness_clipped: bool
    diagnostics: dict
    cited_tool_diversity: float = 0.0
    # Diagnostics logged alongside the score.
    answer_alignment: float = 0.0
    think_analysis: float = 0.0
    citation_integrity: float = 0.0
    mean_copy_ratio: float = 0.0        # how much a step restates its evidence
    frac_verbatim_steps: float = 0.0    # steps that are near-verbatim restatements
    frac_empty_think: float = 0.0       # <think> blocks with no analysis in them


def compute_reward(trace: dict, weights: Optional[dict] = None,
                   faithfulness_clip: float = FAITHFULNESS_CLIP_THRESHOLD) -> RewardBreakdown:
    """Compute the full multi-component reward for a single trace.

    R_total = α1·correctness + α2·faithfulness + α3·coherence
            + α4·query_quality + α5·tool_diversity + α6·tool_appropriateness
            + α7·evidence_relevance - β·no_retrieval_penalty

    If R_faithfulness < faithfulness_clip threshold, R_total is clipped to
    max(0, R_total - 0.5) to discourage citation hallucination.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    # PVIGIL_WEIGHT_OVERRIDE="alpha_think_analysis=0.0,beta_x=0.1" — env-gated so a running job
    # that re-imports this module keeps its original weights unless explicitly told otherwise.
    _ov = os.getenv("PVIGIL_WEIGHT_OVERRIDE", "").strip()
    if _ov:
        for _kv in _ov.split(","):
            if "=" in _kv:
                _k, _v = _kv.split("=", 1)
                try:
                    w[_k.strip()] = float(_v)
                except ValueError:
                    pass

    correct = reward_correctness(trace)
    faith, faith_d = reward_faithfulness(trace)
    coh, coh_d = reward_coherence(trace)
    sg, sg_d = reward_stepwise_groundedness(trace)
    pv, pv_d = reward_process_verification(trace, sg, sg_d)
    qq, qq_d = reward_query_quality(trace)
    td, td_d = reward_tool_diversity(trace)
    ctd, ctd_d = reward_cited_tool_diversity(trace)
    ta, ta_d = reward_tool_appropriateness(trace, trace.get("task_id"))
    tm, tm_d = reward_tool_match(trace, trace.get("task_id"))
    er, er_d = reward_evidence_relevance(trace)
    eu, eu_d = reward_evidence_utilization(trace)
    cb, cb_d = reward_citation_breadth(trace)
    ga, ga_d = reward_graph_alignment(trace)
    nr, nr_d = reward_no_retrieval_penalty(trace, trace.get("task_id"))
    pvp = float(pv_d.get("violation_penalty", 0.0) or 0.0)
    under_steps_pen = max(0.0, 1.0 - float(pv_d.get("grounded_step_gate", 0.0) or 0.0))
    cite_precision = eu_d.get("citation_precision", None)
    stuffing_pen = max(0.0, 1.0 - float(cite_precision)) if cite_precision is not None else 0.0

    # === The process bundle P, normalised to [0,1] ===
    # The verifiers are combined as a weighted average rather than a sum, so that P
    # is on the same scale as correctness and one top-level weight
    # (alpha_process_total) sets the balance between them. The per-component alphas
    # are then relative weights inside the bundle. A component carrying weight 0 in
    # the active set is computed for diagnostics but contributes nothing.
    ci, ci_d = reward_citation_integrity(trace)          # rule-based anti fake-attribution
    think_a, think_d = reward_think_analysis(trace)      # genuine <think> analysis (anti empty-think)
    aa, aa_d = reward_answer_alignment(trace)            # NLI reasoning-chain -> answer (ex-judge)
    # Master switch, off by default, in which case behaviour is unchanged.
    _split_faith = os.getenv("PVIGIL_REWARD_SPLIT_FAITHFULNESS", "0") == "1"
    _proc_terms = [
        (w.get("alpha_stepwise_groundedness", 0.0), sg),   # ANTI-COPY grounding (core signal)
        # Positive structure score: temporal validity x grounded step gate x answer gate.
        # Was never in this list before -- alpha_process_verification was a dead knob, exactly
        # like alpha_citation_breadth. Wired here so "evidence retrieved before it is cited,
        # answer after evidence, >=N grounded steps" is REWARDED instead of penalised.
        (w.get("alpha_process_verification", 0.0) if _split_faith else 0.0, pv),
        (w.get("alpha_answer_alignment", 0.0), aa),        # reasoning actually leads to the answer
        (w.get("alpha_think_analysis", 0.0), think_a),     # think holds real per-case analysis
        (w["alpha_evidence_relevance"], er),
        (w.get("alpha_cited_tool_diversity", 0.0), ctd),   # distinct cited sources
        (w["alpha_query_quality"], qq),
        # Weight 0 in both sets: computed, logged, and not added.
        (w.get("alpha_evidence_utilization", 0.0), eu),
        # "every citation is real" as its own additive axis (it was the faith gate,
        # a multiplier on the WHOLE bundle, which discounted answer_alignment/tool_diversity
        # for an unrelated defect). `faith` = fraction of ref_ids the model emitted in its
        # <evidence> blocks that actually exist in the retrieved pool -- the same citation
        # surface reasoning_cite_pairs is built from, so this is the right measure.
        (w.get("alpha_faithfulness", 0.0) if _split_faith else 0.0, faith),
    ]
    _proc_wsum = sum(wt for wt, _ in _proc_terms)
    process_raw = sum(wt * val for wt, val in _proc_terms)
    process_score = (process_raw / _proc_wsum) if _proc_wsum > 1e-8 else 0.0  # in [0,1]

    # === Faithfulness GATE (anti-hallucination) ===
    # Scale the process bonus by the fraction of cited refs that actually exist in the
    # retrieval pool. Real citations (faith~1.0) -> no effect; hallucinated/dangling refs ->
    # process bonus shrinks proportionally -> a "correct but fabricated-evidence" trace can't
    # bank the process bonus. No citations = nothing to hallucinate = neutral (grounding is
    # already ~0 there via evidence_utilization etc.).
    _n_cited = int(faith_d.get("n_cited", 0) or 0)
    faith_gate = faith if _n_cited > 0 else 1.0
    # Faithfulness stops being a multiplicative gate on the whole bundle.
    # As a gate it contaminated orthogonal components -- a perfect reasoning->answer
    # chain (answer_alignment) got discounted because one citation id was wrong. It is
    # re-entered below as its own additive term (alpha_faithfulness), so "every citation
    # is real" is scored once, on its own axis.
    if _split_faith:
        faith_gate = 1.0

    # === Soft correctness gate on process: process is a bonus earned mostly when correct ===
    # gate_floor keeps SOME process gradient on WRONG answers so hard/c0 prompts still get a
    # learning signal (curriculum) — but a well-argued wrong answer can't out-earn a right one.
    # Tightened 2-tier gate (floor 0.3->0.1): a wrong answer now banks almost no process
    # bonus, so process cannot be farmed without being correct. (3-tier "reasoning-reached-
    # correct" middle tier needs the correct-OPTION TEXT, which the trace lacks — only the
    # letter is present; add later by threading option text into the trace.)
    # g_correct = 0.3 + 0.7 * s_correct. A wrong answer keeps some gradient so
    # that a hard task still teaches something, and can never out-earn a right one.
    correctness_gate = CORRECTNESS_GATE_FLOOR + (1.0 - CORRECTNESS_GATE_FLOOR) * correct
    alpha_process_total = float(
        os.getenv("PVIGIL_ALPHA_PROCESS_TOTAL", str(w.get("alpha_process_total", 1.5)))
    )

    # Penalties: pvp / under_grounded / stuffing are applied MULTIPLICATIVELY below
    # (process_quality_multiplier), so keep them OUT of the additive term to avoid
    # double-counting — which post-normalization would let them exceed the whole positive
    # reward. Only no_retrieval stays additive (it is not in the multiplier).
    empty_think_frac = min(1.0, max(0.0, float(think_d.get("frac_empty", 0.0))))
    ci_violation = min(1.0, max(0.0, 1.0 - ci))
    pvp = min(1.0, max(0.0, pvp))
    stuffing_pen = min(1.0, max(0.0, stuffing_pen))
    penalty_total = (
        w["beta_no_retrieval"] * nr
      + w.get("beta_empty_think", 0.25) * empty_think_frac       # anti empty-think (also in bundle)
      + w.get("beta_citation_integrity", 0.40) * ci_violation    # anti fake-attribution
      + w.get("beta_process_violation_add", 0.30) * pvp          # structural order (cite-before-retrieve)
      + w.get("beta_citation_stuffing_add", 0.20) * stuffing_pen # cite-all / irrelevant citations
    )

    # Q, the product of the three multiplicative penalties. b_nr stays additive
    # and inside the bracket, which is where the published equation puts it.
    process_quality_multiplier = max(0.0, (
        (1.0 - w.get("beta_process_violation", 0.5) * pvp)
        * (1.0 - w.get("beta_under_grounded_steps", 0.5) * under_steps_pen)
        * (1.0 - w.get("beta_citation_stuffing", 0.35) * stuffing_pen)
    ))
    inside_penalty = w["beta_no_retrieval"] * nr

    bracket = (
        w["alpha_correctness"] * correct
      + correctness_gate * faith_gate * alpha_process_total * process_score
      + w.get("alpha_graph_alignment", 0.0) * ga   # shaping on following the cited
        # graph. Reads graph structure rather than text, so a copy-paste trace
        # cannot farm it. Small by construction: it cannot out-earn correctness.
      - inside_penalty
    ) * process_quality_multiplier

    # g_format decides whether any of it counts, and the length penalty is
    # applied outside the gate, as published.
    g_format = format_gate(trace)
    length_term = w.get("gamma_length", 0.0) * length_overrun(trace)
    total = max(0.0, g_format * bracket - length_term)

    clipped = False
    # There is no faithfulness clip. A threshold that fires on every trace is a
    # constant, and a constant cancels in the group-centred advantage; the smooth
    # weight on faithfulness carries the signal instead.
    # if faith < faithfulness_clip and faith_d.get("n_cited", 0) > 0:
    #     total = max(0.0, total - 0.5)
    #     clipped = True

    return RewardBreakdown(
        correctness=correct,
        faithfulness=faith,
        coherence=coh,
        stepwise_groundedness=sg,
        process_verification=pv,
        query_quality=qq,
        tool_diversity=td,
        cited_tool_diversity=ctd,
        tool_appropriateness=ta,
        evidence_relevance=er,
        evidence_utilization=eu,
        citation_breadth=cb,
        graph_alignment=ga,
        process_violation_penalty=pvp,
        under_grounded_steps_penalty=under_steps_pen,
        citation_stuffing_penalty=stuffing_pen,
        process_quality_multiplier=process_quality_multiplier,
        no_retrieval_penalty=nr,
        total=round(total, 4),
        faithfulness_clipped=clipped,
        answer_alignment=aa,
        think_analysis=think_a,
        citation_integrity=ci,
        mean_copy_ratio=float(sg_d.get("mean_copy_ratio", 0.0) or 0.0),
        frac_verbatim_steps=float(sg_d.get("frac_verbatim_steps", 0.0) or 0.0),
        frac_empty_think=float(think_d.get("frac_empty", 0.0) or 0.0),
        diagnostics={
            "faithfulness": faith_d,
            "coherence": coh_d,
            "stepwise_groundedness": sg_d,
            "process_verification": pv_d,
            "query_quality": qq_d,
            "tool_diversity": td_d,
            "cited_tool_diversity": ctd_d,
            "tool_appropriateness": ta_d,
            "evidence_relevance": er_d,
            "evidence_utilization": eu_d,
            "citation_breadth": cb_d,
            "graph_alignment": ga_d,
            "process_quality_multiplier": round(process_quality_multiplier, 3),
            "format_gate": round(g_format, 3),
            "length_penalty": round(length_term, 4),
            "bracket": round(bracket, 4),
            "no_retrieval": nr_d,
        },
    )



# ══════════════════════════════════════════════════════════════════════════
# The entry point verl calls
# ══════════════════════════════════════════════════════════════════════════
# The rollout loop writes its trace into extra_info["_trace"]. The components
# above were written against the evaluation trace schema, which names two of
# the same things differently and carries the turns as one XML string. This
# adapter is the only place that knows about both, so neither side has to.

_BLOCK_TAG = {"think": "think", "analyze": "think", "reasoning": "reasoning",
              "evidence": "evidence", "search": "tool_call", "answer": "answer"}


def _rollout_to_trace(extra_info: Dict[str, Any], data_source: str,
                      solution_str: str, ground_truth: Any) -> dict:
    """Build the trace the verifiers read from what the rollout wrote."""
    tr = dict(extra_info.get("_trace") or {})

    # full_trace: the blocks in the order the model emitted them. Rebuilt
    # rather than taken from the raw text, so that a turn the loop dropped
    # cannot silently remove a reasoning step from the denominator.
    blocks = tr.get("blocks") or []
    if not tr.get("full_trace"):
        parts = []
        for b in sorted(blocks, key=lambda x: x.get("start", 0)):
            tag = _BLOCK_TAG.get(b.get("type", ""), b.get("type", ""))
            if not tag:
                continue
            parts.append(f"<{tag}>{b.get('content', '')}</{tag}>")
        tr["full_trace"] = "\n".join(parts) or (solution_str or "")

    # tool_calls: the retrieval log, under the name the verifiers use. `params`
    # on one side, `args` on the other.
    if not tr.get("tool_calls"):
        tr["tool_calls"] = [
            {"search_id": e.get("search_id"), "tool": e.get("tool"),
             "args": e.get("params") or e.get("args") or {},
             "evidence_text": e.get("evidence_text") or ""}
            for e in (tr.get("retrieved_evidence") or [])
        ]
    tr.setdefault("num_tool_calls", len(tr.get("tool_calls") or []))
    tr.setdefault("num_turns", len(blocks))

    # the answer and the key
    gt = ground_truth if isinstance(ground_truth, dict) else {}
    correct = (gt.get("correct_answer") if gt else None) or tr.get("ground_truth") or ""
    if isinstance(correct, dict):
        correct = correct.get("correct_answer", "")
    tr["correct_answer"] = str(correct or "").strip().upper()[:1]
    if not tr.get("predicted"):
        tr["predicted"] = extract_answer_letter(
            tr.get("answer_output") or solution_str or "")

    tr.setdefault("question", extra_info.get("question", "") or "")
    tr.setdefault("task_id", extra_info.get("task_id") or extra_info.get("ability")
                  or data_source or "")
    return tr


_LETTER_RE = re.compile(r"\b([A-F])\b")


def extract_answer_letter(text: str) -> str:
    """The option letter, taken the same way the benchmark scorer takes it.

    From the <answer> block when there is one, then from a statement of the
    form "the correct answer is X", and otherwise the last single option
    letter in the text. The two must agree: a reward that reads the answer
    differently from the scorer trains for a different target than it reports.
    """
    text = text or ""
    m = _ANSWER_BLOCK_RE.search(text)
    body = m.group(1) if m else text
    m = re.search(r"(?:correct answer is|answer:)\s*\(?([A-F])\b", body, re.I)
    if m:
        return m.group(1).upper()
    letters = _LETTER_RE.findall(body.upper())
    return letters[-1] if letters else ""


def compute_score(data_source: str, solution_str: str, ground_truth: Any,
                  extra_info: Optional[Dict[str, Any]] = None,
                  **kwargs) -> Dict[str, float]:
    """Score one rollout. Returns the total plus every component, for logging."""
    extra_info = extra_info or {}
    trace = _rollout_to_trace(extra_info, data_source, solution_str, ground_truth)
    br = compute_reward(trace)
    d = br.diagnostics or {}
    return {
        "score": float(br.total),
        # verl filters zero-variance groups on this; same value, named for that use
        "group_filter_score": float(br.total),
        "format_gate": float(d.get("format_gate", 0.0)),
        "length_penalty": float(d.get("length_penalty", 0.0)),
        "quality_multiplier": float(br.process_quality_multiplier),
        "correctness": float(br.correctness),
        "faithfulness": float(br.faithfulness),
        "coherence": float(br.coherence),
        "stepwise_groundedness": float(br.stepwise_groundedness),
        "process_verification": float(br.process_verification),
        "query_quality": float(br.query_quality),
        "evidence_relevance": float(br.evidence_relevance),
        "evidence_utilization": float(br.evidence_utilization),
        "citation_breadth": float(br.citation_breadth),
        "cited_tool_diversity": float(br.cited_tool_diversity),
        "no_retrieval_penalty": float(br.no_retrieval_penalty),
        "n_tool_calls": float(trace.get("num_tool_calls") or 0),
    }


# ---------- CLI smoke -------------------------------------------------------

def _smoke(trace_file: str, max_n: int = 50) -> None:
    """Compute reward on first N traces of a jsonl file and print stats."""
    rows = []
    with open(trace_file) as f:
        for i, line in enumerate(f):
            if i >= max_n:
                break
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    print(f"Loaded {len(rows)} traces from {trace_file}")
    if not rows:
        return

    breakdowns = [compute_reward(t) for t in rows]
    n = len(breakdowns)
    print()
    print("=== Per-component mean over sample ===")
    print(f"  correctness:           {sum(b.correctness   for b in breakdowns)/n:.3f}")
    print(f"  faithfulness:          {sum(b.faithfulness  for b in breakdowns)/n:.3f}")
    print(f"  coherence:             {sum(b.coherence     for b in breakdowns)/n:.3f}")
    print(f"  query_quality:         {sum(b.query_quality for b in breakdowns)/n:.3f}")
    print(f"  no_retrieval_penalty:  {sum(b.no_retrieval_penalty for b in breakdowns)/n:.3f}")
    print(f"  total:                 {sum(b.total         for b in breakdowns)/n:.3f}")
    print(f"  faithfulness_clipped:  {sum(1 for b in breakdowns if b.faithfulness_clipped)}/{n}")
    print()
    print("=== First trace breakdown ===")
    b = breakdowns[0]
    print(f"  pair_id: {rows[0].get('pair_id')}")
    print(f"  is_correct: {rows[0].get('is_correct')}")
    print(f"  num_tool_calls: {rows[0].get('num_tool_calls')}")
    print(f"  correctness:           {b.correctness}")
    print(f"  faithfulness:          {b.faithfulness:.3f}  diag={b.diagnostics['faithfulness']}")
    print(f"  coherence:             {b.coherence:.3f}  diag={b.diagnostics['coherence']}")
    print(f"  query_quality:         {b.query_quality:.3f}")
    print(f"  no_retrieval_penalty:  {b.no_retrieval_penalty}")
    print(f"  total:                 {b.total}")
    print(f"  clipped:               {b.faithfulness_clipped}")


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--trace_file", required=True)
    p.add_argument("--max_n", type=int, default=50)
    args = p.parse_args()
    _smoke(args.trace_file, args.max_n)


if __name__ == "__main__":
    main()
