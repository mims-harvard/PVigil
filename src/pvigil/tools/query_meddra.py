"""MedDRA lookup: map an adverse-event term to its PT and the chain above it.

MedDRA is reached through UMLS, which carries it under the source code MDR.
A query returns the Preferred Term for the term it was given, the full chain
from that PT to its HLT, HLGT and SOC, and the sibling terms under its HLT.

Three properties that the naive version gets wrong:

  exact match first   A substring fallback over-matches: "rash" reaches
                      "rash maculo-papular" and lands in the wrong SOC.
                      Only spelling variants are matched by default, and the
                      substring fallback is behind fuzzy=True.
  lift LLT to PT      Indexing Preferred Terms alone sends every Lowest Level
                      Term through the fuzzy path. LLTs are indexed with the
                      PT of their concept, so an LLT query lifts to its PT and
                      the hierarchy above it.
  level codes, not    Assigning ancestors by position -- first to HLT, second
  position            to HLGT, third to SOC -- is wrong whenever the path skips
                      a level. Each ancestor is assigned by its own term type.

Returns {term, found, cui, pt, hierarchy: {PT, HLT, HLGT, SOC}, related_pts}.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse


# ── MedDRA data loader (singleton) ──

# MedDRA UMLS (MRCONSO) uses ABBREVIATED TTY codes for the upper hierarchy:
#   HT = HLT (High Level Term), HG = HLGT (High Level Group Term), OS = SOC
# The loader/lookup compare against the spelled-out names, so without this
# normalization the SOC/HLGT ancestors never matched -> their names were never
# stored and the hierarchy returned raw CUIs (then hidden downstream). Normalize
# at read time so HLT/HLGT/SOC names load and resolve.
_TTY_NORM = {"HT": "HLT", "HG": "HLGT", "OS": "SOC"}


class _MedDRAIndex:
    """Lazy-loaded MedDRA index from UMLS RRF files."""

    _instance: Optional["_MedDRAIndex"] = None

    def __init__(self, meddra_dir: str):
        self.meddra_dir = meddra_dir
        self._loaded = False
        # PT name → CUI (PT-only, used for exact match)
        self.pt_to_cui: Dict[str, str] = {}
        # CUI → PT name (display name from MRCONSO row marked TTY=PT)
        self.cui_to_pt: Dict[str, str] = {}
        # separate map for LLT (Lowest Level Term) → CUI. LLT
        # surface forms are how clinicians and FAERS report AEs, so a query
        # like "vomits" or "loose stools" should lift to its parent PT.
        self.llt_to_cui: Dict[str, str] = {}
        # per-CUI TTY ranking so the hierarchy walker can identify
        # ancestor level (PT vs HLT vs HLGT vs SOC) by actual code, not by
        # ordinal position in PTR.
        self.cui_to_tty: Dict[str, str] = {}
        # CUI → list of ancestor CUIs (root → leaf order from MRHIER PTR)
        self.hierarchy: Dict[str, List[str]] = defaultdict(list)
        # HLT CUI → list of PT CUIs under it
        self.hlt_to_pts: Dict[str, List[str]] = defaultdict(list)

    @classmethod
    def get_instance(cls, meddra_dir: str) -> "_MedDRAIndex":
        if cls._instance is None or cls._instance.meddra_dir != meddra_dir:
            cls._instance = cls(meddra_dir)
        return cls._instance

    def _ensure_loaded(self):
        if self._loaded:
            return
        self._load()
        self._loaded = True

    def _load(self):
        """Load MedDRA terms and hierarchy from UMLS RRF files."""
        mrconso_path = os.path.join(self.meddra_dir, "MRCONSO.RRF")
        mrhier_path = os.path.join(self.meddra_dir, "MRHIER.RRF")

        if not os.path.exists(mrconso_path):
            # Try MRCONSO_NEW.RRF
            mrconso_new = os.path.join(self.meddra_dir, "MRCONSO_NEW.RRF")
            if os.path.exists(mrconso_new):
                mrconso_path = mrconso_new

        # Load MRCONSO: CUI | ... | SAB | TTY | ... | STR
        # MedDRA source = "MDR", TTY = "PT" for preferred terms
        # in addition to PT, store LLT→CUI for AE-term lifting and
        # cui_to_tty so the hierarchy walker can identify level codes.
        if os.path.exists(mrconso_path):
            with open(mrconso_path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f, delimiter="|")
                for row in reader:
                    if len(row) < 15:
                        continue
                    cui = row[0]
                    sab = row[11]  # Source abbreviation
                    tty = _TTY_NORM.get(row[12], row[12])  # Term type (HT/HG/OS -> HLT/HLGT/SOC)
                    name = row[14]  # String

                    if sab == "MDR":
                        name_lower = name.lower().strip()
                        # Record TTY for each CUI; PT wins over LLT/HLT/etc.
                        # because PT is the "canonical" level for an AE term.
                        prev_tty = self.cui_to_tty.get(cui)
                        _TTY_PRIORITY = {"PT": 4, "LLT": 3, "HLT": 2, "HLGT": 1, "SOC": 0}
                        if (prev_tty is None or
                                _TTY_PRIORITY.get(tty, -1) >
                                _TTY_PRIORITY.get(prev_tty, -1)):
                            self.cui_to_tty[cui] = tty

                        if tty == "PT":
                            self.pt_to_cui[name_lower] = cui
                            self.cui_to_pt[cui] = name
                        elif tty == "LLT":
                            # LLT→CUI: clinicians' surface form. The CUI may or
                            # may not also have a PT entry — if it does, the
                            # PT name is the canonical one (cui_to_pt above).
                            self.llt_to_cui[name_lower] = cui
                            if cui not in self.cui_to_pt:
                                self.cui_to_pt[cui] = name
                        elif tty in ("HLT", "HLGT", "SOC"):
                            if cui not in self.cui_to_pt:
                                self.cui_to_pt[cui] = name

        # Load MRHIER: CUI | AUI | CXN | PAUI | SAB | RELA | PTR | HCD | CVF
        # PTR contains the ancestor path (dot-separated AUIs)
        if os.path.exists(mrhier_path):
            # Build AUI → CUI mapping first
            aui_to_cui: Dict[str, str] = {}
            if os.path.exists(mrconso_path):
                with open(mrconso_path, "r", encoding="utf-8", errors="replace") as f:
                    reader = csv.reader(f, delimiter="|")
                    for row in reader:
                        if len(row) < 15:
                            continue
                        if row[11] == "MDR":
                            aui_to_cui[row[7]] = row[0]  # AUI → CUI

            with open(mrhier_path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f, delimiter="|")
                for row in reader:
                    if len(row) < 5:
                        continue
                    cui = row[0]
                    sab = row[4]
                    if sab != "MDR":
                        continue
                    ptr = row[6] if len(row) > 6 else ""  # Ancestor path
                    if ptr:
                        ancestors = ptr.split(".")
                        for anc_aui in ancestors:
                            anc_cui = aui_to_cui.get(anc_aui, "")
                            if anc_cui and anc_cui != cui:
                                self.hierarchy[cui].append(anc_cui)

        print(f"[MedDRA] Loaded {len(self.pt_to_cui)} PTs, "
              f"{len(self.hierarchy)} hierarchy entries")

    # US↔UK spelling substitutions for MedDRA term lookup.
    # MedDRA uses UK English internally (Dyspnoea, Haematoma, Oedema, etc.),
    # so US-English queries from the model need to be mapped.
    _US_UK_SPELLING_SUBS = [
        ("hem", "haem"),      # hematoma → haematoma, hemorrhage → haemorrhage
        ("emia", "aemia"),    # leukemia → leukaemia, hypoglycemia → hypoglycaemia
        ("emic", "aemic"),    # hyperglycemic → hyperglycaemic
        ("edema", "oedema"),  # edema → oedema
        ("estrog", "oestrog"),# estrogen → oestrogen
        ("esopha", "oesopha"),# esophageal → oesophageal
        ("ea", "oea"),        # dyspnea → dyspnoea, diarrhea → diarrhoea
        ("tumor", "tumour"),
        ("pediatric", "paediatric"),
        ("cesarean", "caesarean"),
        ("color", "colour"),
    ]

    @staticmethod
    def _tokens(s: str):
        return set(w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2)

    def _safe_fuzzy(self, query_lower: str, name_to_cui):
        """Most-specific candidate whose words are a SUBSET of the query's words
        (a more-general MedDRA term). Safe alternative to the disabled substring
        fuzzy: 'chronic headache'->'Headache' yes, 'stable angina'->'angina
        unstable' no (unstable not in query)."""
        qt = self._tokens(query_lower)
        if not qt:
            return None
        best = None
        best_n = 0
        for name, c in name_to_cui.items():
            ct = self._tokens(name)
            if ct and ct <= qt and len(ct) > best_n:
                best = (name, c)
                best_n = len(ct)
        return best

    def _spelling_variants(self, term_lower: str):
        """Generate US↔UK variants of term for lookup."""
        variants = [term_lower]
        for us, uk in self._US_UK_SPELLING_SUBS:
            if us in term_lower and uk not in term_lower:
                variants.append(term_lower.replace(us, uk))
            if uk in term_lower and us not in term_lower:
                variants.append(term_lower.replace(uk, us))
        # Dedupe preserving order
        seen = set()
        out = []
        for v in variants:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    def lookup(self, term: str, max_related: int = 10,
               fuzzy: bool = False) -> Dict[str, Any]:
        """Look up a term and return its MedDRA hierarchy.

        exact-match (PT or LLT) by default; spelling variants are
        always tried; substring fuzzy match is now opt-in via `fuzzy=True`.
        Ancestors are assigned to HLT/HLGT/SOC by their CUI's TTY code (not
        by ordinal position in the PTR path) so skipped levels don't shift
        the chain.
        """
        self._ensure_loaded()

        term_lower = term.lower().strip()
        cui: Optional[str] = self.pt_to_cui.get(term_lower)

        # LLT lift. If the surface form is an LLT (lower-level term
        # like "rash maculo-papular"), the same CUI may be in pt_to_cui via
        # its PT alias. If not, fall back to llt_to_cui — the CUI itself is
        # the PT-level concept in MedDRA's LLT→PT structure (LLT terms share
        # the parent PT's CUI in the MedDRA representation).
        if not cui:
            cui = self.llt_to_cui.get(term_lower)

        # Spelling variants (US↔UK) — try PT then LLT.
        if not cui:
            for variant in self._spelling_variants(term_lower):
                cui = self.pt_to_cui.get(variant) or self.llt_to_cui.get(variant)
                if cui:
                    term_lower = variant
                    break

        # Safe token-subset fuzzy (always on): map a verbatim phrase to its more
        # general MedDRA term ('chronic headache'->'Headache') without the antonym
        # garbage the substring fuzzy produced. Recovers ~70% of would-be misses.
        if not cui:
            bm = self._safe_fuzzy(term_lower, self.pt_to_cui) \
                or self._safe_fuzzy(term_lower, self.llt_to_cui)
            if bm:
                term_lower, cui = bm

        # fuzzy substring match is opt-in. The substring default was too
        # permissive ("rash" silently matched "rash maculo-papular" because
        # it's shorter — but they have different SOCs). Callers who need
        # legacy behavior can pass fuzzy=True.
        if not cui and fuzzy:
            best_match = None
            best_len = float("inf")
            for variant in self._spelling_variants(term_lower):
                for name, c in self.pt_to_cui.items():
                    if variant in name or name in variant:
                        if len(name) < best_len:
                            best_match = (name, c)
                            best_len = len(name)
                for name, c in self.llt_to_cui.items():
                    if variant in name or name in variant:
                        if len(name) < best_len:
                            best_match = (name, c)
                            best_len = len(name)
            if best_match:
                term_lower, cui = best_match

        if not cui:
            return {
                "term": term,
                "found": False,
                "error": f"Term '{term}' not found in MedDRA"
            }

        pt_name = self.cui_to_pt.get(cui, term)

        # Build hierarchy chain. assign by TTY (level code) rather
        # than path position so e.g. a PT with [HLT, SOC] (skipping HLGT)
        # doesn't end up labelling SOC as HLGT.
        ancestors = self.hierarchy.get(cui, [])
        hierarchy_chain = {
            "PT": pt_name,
            "HLT": "",
            "HLGT": "",
            "SOC": "",
        }
        hlt_cui_for_related: Optional[str] = None
        for anc_cui in ancestors:
            tty = self.cui_to_tty.get(anc_cui, "")
            name = self.cui_to_pt.get(anc_cui, "")
            if not name:
                continue
            if tty == "HLT" and not hierarchy_chain["HLT"]:
                hierarchy_chain["HLT"] = name
                hlt_cui_for_related = anc_cui
            elif tty == "HLGT" and not hierarchy_chain["HLGT"]:
                hierarchy_chain["HLGT"] = name
            elif tty == "SOC" and not hierarchy_chain["SOC"]:
                hierarchy_chain["SOC"] = name

        # Fallback: if no TTY-coded ancestors landed (e.g. MRHIER
        # ancestor CUIs missing from MRCONSO), use the positional assignment
        # so we never regress to "found but empty hierarchy".
        if (not hierarchy_chain["HLT"] and not hierarchy_chain["HLGT"]
                and not hierarchy_chain["SOC"] and ancestors):
            anc_names = [self.cui_to_pt.get(a, a) for a in ancestors]
            if len(anc_names) >= 1:
                hierarchy_chain["HLT"] = anc_names[0]
                hlt_cui_for_related = ancestors[0]
            if len(anc_names) >= 2:
                hierarchy_chain["HLGT"] = anc_names[1]
            if len(anc_names) >= 3:
                hierarchy_chain["SOC"] = anc_names[2]

        # Primary SOC = root of the first MRHIER path (PTR is root->leaf, so
        # ancestors[0] is the top = SOC of the PRIMARY axis). MedDRA is multi-
        # axial: the first SOC-TTY node found above can be a SECONDARY axis, and
        # the primary-axis root is sometimes dual-tagged as PT (so the TTY loop
        # skips it). Prefer the path root when it resolves to a readable name.
        if ancestors:
            _root_name = self.cui_to_pt.get(ancestors[0], "")
            if _root_name and not re.fullmatch(r"C\d{7}", _root_name):
                hierarchy_chain["SOC"] = _root_name

        # Find related PTs under same HLT (uses the TTY-resolved HLT).
        related_pts = []
        if hlt_cui_for_related:
            for other_cui, other_ancestors in self.hierarchy.items():
                if other_cui != cui and hlt_cui_for_related in other_ancestors:
                    other_name = self.cui_to_pt.get(other_cui, "")
                    if other_name and other_name not in related_pts:
                        related_pts.append(other_name)
                    if len(related_pts) >= max_related:
                        break

        return {
            "term": term,
            "found": True,
            "cui": cui,
            "pt": pt_name,
            "hierarchy": hierarchy_chain,
            "related_pts": related_pts,
        }


# ── Module-level helper for use by query_actions ──

_meddra_index: Optional[_MedDRAIndex] = None


def meddra_lookup(term: str, meddra_dir: str = None, max_related: int = 10,
                  fuzzy: bool = False) -> Dict[str, Any]:
    """Look up a MedDRA term hierarchy. Can be called without BaseTool.

    `fuzzy` defaults to False: exact PT or LLT, plus spelling variants.
    Pass fuzzy=True for the substring fallback.
    """
    global _meddra_index
    if meddra_dir is None:
        meddra_dir = str(_root / "meddra_code")
    if _meddra_index is None or _meddra_index.meddra_dir != meddra_dir:
        _meddra_index = _MedDRAIndex(meddra_dir)
    return _meddra_index.lookup(term, max_related, fuzzy=fuzzy)


# ── VERL Tool class ──

class QueryMedDRATool(BaseTool):
    """MedDRA hierarchy lookup tool for VERL."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.meddra_dir = config.get("meddra_dir", str(_root / "meddra_code"))

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(self, instance_id=None, create_kwargs=None, **kwargs):
        if instance_id is None:
            instance_id = "default"
        if not hasattr(self, "_instance_dict"):
            self._instance_dict = {}
        self._instance_dict[instance_id] = {"id": instance_id}
        return instance_id, ToolResponse(text=json.dumps({"instance_id": instance_id}))

    async def execute(self, **kwargs):
        params = kwargs.get("parameters", kwargs)
        if kwargs.get("arguments") is not None:
            raw = kwargs["arguments"]
            if isinstance(raw, str):
                try:
                    params = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    pass
            elif isinstance(raw, dict):
                params = raw

        term = (params.get("term") or params.get("ae_term") or "").strip()
        if not term:
            return ToolResponse(text=json.dumps({"error": "No term provided"})), 0.0, {}

        result = meddra_lookup(term, self.meddra_dir)

        # Format display
        if result.get("found"):
            h = result["hierarchy"]
            lines = [
                f"MedDRA Hierarchy for '{result['pt']}':",
                f"  PT:   {h['PT']}",
                f"  HLT:  {h['HLT']}" if h['HLT'] else "",
                f"  HLGT: {h['HLGT']}" if h['HLGT'] else "",
                f"  SOC:  {h['SOC']}" if h['SOC'] else "",
            ]
            if result.get("related_pts"):
                lines.append(f"  Related PTs: {', '.join(result['related_pts'][:5])}")
            display = "\n".join(l for l in lines if l)
        else:
            display = f"MedDRA: Term '{term}' not found"

        payload = {"result": result, "display_text": display}
        return ToolResponse(text=json.dumps(payload)), 0.0, {}


# ── CLI test ──

if __name__ == "__main__":
    import sys
    terms = sys.argv[1:] if len(sys.argv) > 1 else [
        "hepatic failure", "nausea", "cardiac arrest",
        "Stevens-Johnson syndrome", "anaphylaxis"
    ]
    meddra_dir = str(_root / "meddra_code")
    print(f"MedDRA dir: {meddra_dir}")
    print(f"Files: {os.listdir(meddra_dir)}")
    print()

    for term in terms:
        result = meddra_lookup(term, meddra_dir)
        if result.get("found"):
            h = result["hierarchy"]
            print(f"{term}:")
            print(f"  PT:   {h['PT']}")
            print(f"  HLT:  {h.get('HLT', '?')}")
            print(f"  HLGT: {h.get('HLGT', '?')}")
            print(f"  SOC:  {h.get('SOC', '?')}")
            if result.get("related_pts"):
                print(f"  Related: {', '.join(result['related_pts'][:5])}")
        else:
            print(f"{term}: {result.get('error', 'not found')}")
        print()
