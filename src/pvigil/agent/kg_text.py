"""Lightweight KG-edge verbalization — turns a graph triple (src, rel, tgt) into a
clinical sentence. Dependency-free copy of the query actions'
_KG_REL_TEMPLATES / _verbalize_kg_edge, so the RL agent loop and the SFT reformat can call
it WITHOUT importing the heavy retriever module (torch/faiss). Keep in sync with the
retriever's templates. Same relation string -> same sentence everywhere (RL == SFT).
"""
import os
import re

# Opaque, non-actionable entity IDs (ChEMBL / dev codes / ZINC / raw CUI). An edge to
# one carries no PV-usable meaning, so verbalize_kg_edge returns "" and callers skip it.
# Keep in sync with query_actions._OPAQUE_ENTITY.
_OPAQUE_ENTITY = re.compile(
    r"^(?:CHEMBL|SCHEMBL|ZINC|BDBM|DB)\d+$"
    r"|^[A-Z]{1,4}[- ]?\d{4,}[A-Z]?$"
    r"|^C\d{7}$",
    re.IGNORECASE,
)


def _is_opaque_entity(name: str) -> bool:
    n = (name or "").strip()
    return bool(n) and bool(_OPAQUE_ENTITY.match(n))

# Suppression of low-information relation types. Off by default, so the default
# behaviour is unchanged.
#
# The motivating case is "synergistic interaction": 1,174,668 drug-drug edges in
# the knowledge graph, covering 4,212 drugs, median degree 448, and the edge
# carries only the relation name -- no mechanism, no direction, no severity, no
# confidence, no source. That is close to zero bits, and on questions of the form
# "do these drugs interact?" it is actively misleading, because its presence
# reads as evidence of an interaction.
#
# Usage: PVIGIL_KG_SUPPRESS_RELS="synergistic interaction" (comma separated).
# Returning "" makes the caller skip the edge, the same path _is_opaque_entity
# already uses.
_SUPPRESS_RELS = {r.strip().lower() for r in os.getenv("PVIGIL_KG_SUPPRESS_RELS", "").split(",") if r.strip()}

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


_KG_HDR = re.compile(r"^\s*([A-Za-z_ ]+):\s*(.+?)\s*$")


def normalize_kg_text(text: str) -> str:
    """Convert arrow-triple KG text (server-rendered 'drug: X\\n → rel → Y' adjacency
    blocks) into verbalized prose sentences AND drop edges to opaque identifiers.
    Idempotent (prose has no arrows). Header lines ('drug: NAME') set the implicit
    subject for arrow lines that begin with '→'. Mirror of the tool's _normalize_kg_text
    so the agent can clean item text at the model/reward boundary WITHOUT importing the
    heavy retriever module."""
    if not isinstance(text, str) or not any(a in text for a in ("→", "->", "←", "<-")):
        return text
    subj = ""
    out = []
    for line in text.replace("->", "→").replace("<-", "←").splitlines():
        if "→" in line:                       # outgoing: (subj|src) → rel → tgt
            parts = [p.strip() for p in line.split("→")]
            parts[0] = parts[0].lstrip("-• ").strip()
            if len(parts) == 3:
                v = verbalize_kg_edge(parts[0] or subj, parts[1], parts[2])
            elif len(parts) == 2:
                v = verbalize_kg_edge(subj, parts[0], parts[1])
            else:
                out.append(line); continue
            if v:
                out.append("  - " + v)
        elif "←" in line:                     # incoming: tgt ← rel ← src  ==>  src → rel → tgt
            parts = [p.strip() for p in line.split("←")]
            parts[0] = parts[0].lstrip("-• ").strip()
            if len(parts) == 3:
                v = verbalize_kg_edge(parts[2] or subj, parts[1], parts[0] or subj)
            elif len(parts) == 2:
                v = verbalize_kg_edge(parts[1] or subj, parts[0], subj)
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


def verbalize_kg_edge(src: str, rel: str, tgt: str) -> str:
    """Render a KG triple as a clinical sentence; "" when an endpoint is an opaque
    identifier (caller skips it); falls back to 'SRC rel TGT.'."""
    if _is_opaque_entity(src) or _is_opaque_entity(tgt):
        return ""
    s = (str(src or "").strip() or "?")
    t = (str(tgt or "").strip() or "?")
    r = str(rel or "").strip().lower()
    if r in _SUPPRESS_RELS:          # see _SUPPRESS_RELS above
        return ""
    tmpl = _KG_REL_TEMPLATES.get(r)
    if tmpl:
        return tmpl.format(s=s, t=t) + "."
    r_disp = r.replace("_", " ") if r else "is related to"
    return f"{s} {r_disp} {t}."
