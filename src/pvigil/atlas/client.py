"""
HTTP client for the PVAtlas query server, used by RL training and by the
dataset builders. PVigil talks to PVAtlas over HTTP only.

Example:
  from pvigil.atlas.client import PVAtlasClient
  client = PVAtlasClient("http://localhost:8010")
  sections = client.retrieve_pv_section("warfarin bleeding", top_k=3)
  entities = client.retrieve_entity_by_query("metformin", entity_type="drug", top_k=5)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

try:
    import requests
except ImportError:
    requests = None

try:
    import aiohttp
except ImportError:
    aiohttp = None


class PVAtlasClient:
    """Sync HTTP client for PVAtlas Query Server."""

    def __init__(self, base_url: str = "http://localhost:8010", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        if requests is None:
            raise ImportError("pip install requests")

    def _post(self, path: str, json_body: Dict[str, Any]) -> Dict[str, Any]:
        r = requests.post(
            f"{self.base_url}{path}",
            json=json_body,
            timeout=self.timeout,
            headers={"Content-Type": "application/json"},
        )
        r.raise_for_status()
        return r.json()

    def health(self) -> Dict[str, Any]:
        r = requests.get(f"{self.base_url}/health", timeout=10)
        r.raise_for_status()
        return r.json()

    def status(self) -> Dict[str, Any]:
        r = requests.get(f"{self.base_url}/status", timeout=10)
        r.raise_for_status()
        return r.json()

    def retrieve_pv_section(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """Convenience: section retrieval limited to PV guideline. Calls retrieve_section(..., guideline_type=\"pv\")."""
        return self.retrieve_section(query, top_k=top_k, guideline_type="pv")

    def retrieve_clinical_section(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """Convenience: section retrieval limited to clinical guideline. Calls retrieve_section(..., guideline_type=\"clinical\")."""
        return self.retrieve_section(query, top_k=top_k, guideline_type="clinical")

    def retrieve_section(
        self,
        query: str,
        top_k: int = 20,
        guideline_type: Optional[str] = None,
        region: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        body = {"query": query, "top_k": top_k}
        if guideline_type:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        data = self._post("/retrieve_section", body)
        if not data.get("success"):
            return []
        return [self._section_item_to_dict(x) for x in data.get("results", [])]

    def retrieve(self, query: str, top_k: int = 20, guideline_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Unified retrieve (same as retrieve_section)."""
        return self.retrieve_section(query, top_k, guideline_type)

    def retrieve_entity_by_cui(self, cui: str, entity_type: str = "drug") -> List[Dict[str, Any]]:
        data = self._post("/retrieve_entity_by_cui", {"cui": cui, "entity_type": entity_type})
        if not data.get("success"):
            return []
        return data.get("results", [])

    def retrieve_entity_by_query(
        self,
        query: str,
        entity_type: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        body = {"query": query, "top_k": top_k}
        if entity_type:
            body["entity_type"] = entity_type
        data = self._post("/retrieve_entity_by_query", body)
        if not data.get("success"):
            return []
        return data.get("results", [])

    def retrieve_subgraph(
        self,
        node_ids: List[str],
        radius: int = 2,
        max_nodes: int = 100,
    ) -> Dict[str, Any]:
        """K-hop subgraph: given seed node_ids, return the subgraph nodes and edges."""
        data = self._post("/retrieve_subgraph", {"node_ids": node_ids, "radius": radius, "max_nodes": max_nodes})
        if not data.get("success"):
            return {"nodes": [], "edges": [], "error": data.get("error")}
        return {"nodes": data.get("nodes", []), "edges": data.get("edges", [])}

    def retrieve_entity_subgraph(
        self,
        cui: Optional[str] = None,
        query: Optional[str] = None,
        entity_type: str = "drug",
        radius: int = 2,
        max_nodes: int = 100,
        top_k_entities: int = 5,
    ) -> Dict[str, Any]:
        """Resolve entities by CUI or by query, then return the subgraph around them."""
        body = {"entity_type": entity_type, "radius": radius, "max_nodes": max_nodes, "top_k_entities": top_k_entities}
        if cui:
            body["cui"] = cui
        if query:
            body["query"] = query
        data = self._post("/retrieve_entity_subgraph", body)
        if not data.get("success"):
            return {"nodes": [], "edges": [], "error": data.get("error")}
        return {"nodes": data.get("nodes", []), "edges": data.get("edges", [])}

    def retrieve_question_context(
        self,
        question: str,
        top_k_sections: int = 20,
        top_k_entities: int = 5,
        guideline_type: Optional[str] = None,
        region: Optional[str] = None,
        scope: Optional[str] = None,
        subgraph_radius: int = 1,
        max_subgraph_nodes: int = 100,
        simplify_subgraph: bool = True,
        relation_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """One call per question: the relevant guideline sections, the relevant
        entities, and the minimal subgraph they form. region, scope and
        relation_types are optional."""
        body = {
            "question": question,
            "top_k_sections": top_k_sections,
            "top_k_entities": top_k_entities,
            "subgraph_radius": subgraph_radius,
            "max_subgraph_nodes": max_subgraph_nodes,
            "simplify_subgraph": simplify_subgraph,
        }
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        if relation_types is not None:
            body["relation_types"] = relation_types
        data = self._post("/retrieve_question_context", body)
        if not data.get("success"):
            return {"sections": [], "entities": [], "subgraph": {"nodes": [], "edges": []}, "error": data.get("error")}
        return {
            "sections": data.get("sections", []),
            "entities": data.get("entities", []),
            "subgraph": data.get("subgraph", {"nodes": [], "edges": []}),
        }

    def retrieve_guideline_only(
        self,
        question: str,
        guideline_type: Optional[str] = None,
        top_k: int = 20,
        region: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Guideline-only: semantic search for sections by question. No subgraph. Optional region (origin) and scope (global/local)."""
        body = {"question": question, "top_k": top_k}
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        data = self._post("/retrieve_guideline", body)
        if not data.get("success"):
            return {"sections": [], "error": data.get("error")}
        return {"sections": data.get("sections", [])}

    def retrieve_guideline_multi_query(
        self,
        queries: List[str],
        guideline_type: Optional[str] = None,
        top_k: int = 20,
        region: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Multi-query guideline retrieval: runs multiple focused queries server-side and merges results."""
        body: Dict[str, Any] = {"queries": queries, "top_k": top_k}
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        try:
            data = self._post("/retrieve_guideline_multi_query", body)
        except Exception:
            # Fallback: call single-query for each query and merge client-side
            seen: Dict[str, float] = {}
            best: Dict[str, Any] = {}
            for q in queries:
                if not q.strip():
                    continue
                res = self.retrieve_guideline_only(q, guideline_type=guideline_type, top_k=top_k, region=region, scope=scope)
                for s in res.get("sections", []):
                    sid = s.get("section_id") or s.get("section_node_id") or ""
                    sc = float(s.get("score", 0.0))
                    if sid and (sid not in seen or sc > seen[sid]):
                        seen[sid] = sc
                        best[sid] = s
            sections = sorted(best.values(), key=lambda x: -float(x.get("score", 0.0)))[:top_k]
            return {"sections": sections}
        if not data.get("success"):
            return {"sections": [], "error": data.get("error")}
        return {"sections": data.get("sections", [])}

    def retrieve_subgraph_by_terms_only(
        self,
        terms: List[str],
        subgraph_radius: int = 1,
        max_subgraph_nodes: int = 100,
        max_subgraph_edges: int = 100,
        simplify_subgraph: bool = True,
        relation_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Subgraph only: the server maps terms to CUIs, then retrieves the
        subgraph. relation_types optionally keeps just the relevant edges."""
        body = {
            "terms": terms,
            "subgraph_radius": subgraph_radius,
            "max_subgraph_nodes": max_subgraph_nodes,
            "max_subgraph_edges": max_subgraph_edges,
            "simplify_subgraph": simplify_subgraph,
        }
        if relation_types is not None:
            body["relation_types"] = relation_types
        data = self._post("/retrieve_subgraph_by_terms", body)
        if not data.get("success"):
            return {"entities": [], "subgraph": {"nodes": [], "edges": []}, "error": data.get("error")}
        return {
            "entities": data.get("entities", []),
            "subgraph": data.get("subgraph", {"nodes": [], "edges": []}),
            "neo4j_used": data.get("neo4j_used"),
        }

    def retrieve_context_by_terms(
        self,
        terms: List[str],
        question: Optional[str] = None,
        guideline_type: Optional[str] = None,
        region: Optional[str] = None,
        scope: Optional[str] = None,
        top_k_sections: int = 20,
        subgraph_radius: int = 1,
        max_subgraph_nodes: int = 100,
        simplify_subgraph: bool = True,
        relation_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """The agent passes terms; the server does terms -> CUI -> subgraph.
        region, scope and relation_types are optional."""
        body = {
            "terms": terms,
            "top_k_sections": top_k_sections,
            "subgraph_radius": subgraph_radius,
            "max_subgraph_nodes": max_subgraph_nodes,
            "simplify_subgraph": simplify_subgraph,
        }
        if question is not None:
            body["question"] = question
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        if relation_types is not None:
            body["relation_types"] = relation_types
        data = self._post("/retrieve_context_by_terms", body)
        if not data.get("success"):
            return {"sections": [], "entities": [], "subgraph": {"nodes": [], "edges": []}, "error": data.get("error")}
        return {
            "sections": data.get("sections", []),
            "entities": data.get("entities", []),
            "subgraph": data.get("subgraph", {"nodes": [], "edges": []}),
        }

    def retrieve_context_by_cuis(
        self,
        cuis: List[str],
        question: Optional[str] = None,
        guideline_type: Optional[str] = None,
        region: Optional[str] = None,
        scope: Optional[str] = None,
        top_k_sections: int = 20,
        subgraph_radius: int = 1,
        max_subgraph_nodes: int = 100,
        simplify_subgraph: bool = True,
        relation_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """A list of CUIs -> resolved entities -> subgraph. question, region, scope
        and relation_types are optional."""
        body = {
            "cuis": cuis,
            "top_k_sections": top_k_sections,
            "subgraph_radius": subgraph_radius,
            "max_subgraph_nodes": max_subgraph_nodes,
            "simplify_subgraph": simplify_subgraph,
        }
        if question is not None:
            body["question"] = question
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        if relation_types is not None:
            body["relation_types"] = relation_types
        data = self._post("/retrieve_context_by_cuis", body)
        if not data.get("success"):
            return {"sections": [], "entities": [], "subgraph": {"nodes": [], "edges": []}, "error": data.get("error")}
        return {
            "sections": data.get("sections", []),
            "entities": data.get("entities", []),
            "subgraph": data.get("subgraph", {"nodes": [], "edges": []}),
        }

    def graph_coherence(self, nodes_a: List[str], nodes_b: List[str]) -> Dict[str, Any]:
        """Whether two sets of nodes are connected in the knowledge graph. Returns
        coherence_score, connected and connected_pairs. Used by the reward."""
        data = self._post("/graph_coherence", {"nodes_a": nodes_a, "nodes_b": nodes_b})
        if not data.get("success"):
            return {"coherence_score": 0.0, "connected": False, "connected_pairs": [], "error": data.get("error")}
        return {
            "coherence_score": data.get("coherence_score", 0.0),
            "connected": data.get("connected", False),
            "connected_pairs": data.get("connected_pairs", []),
        }

    @staticmethod
    def _section_item_to_dict(x: Any) -> Dict[str, Any]:
        if isinstance(x, dict):
            return x
        return dict(x) if hasattr(x, "__iter__") else {}


class PVAtlasClientAsync:
    """Async HTTP client for use in async VERL/agent loops."""

    def __init__(self, base_url: str = "http://localhost:8010", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        if aiohttp is None:
            raise ImportError("pip install aiohttp")

    async def _post(self, session: aiohttp.ClientSession, path: str, json_body: Dict[str, Any]) -> Dict[str, Any]:
        async with session.post(
            f"{self.base_url}{path}",
            json=json_body,
            timeout=aiohttp.ClientTimeout(total=self.timeout),
        ) as r:
            r.raise_for_status()
            return await r.json()

    async def health(self) -> Dict[str, Any]:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{self.base_url}/health", timeout=aiohttp.ClientTimeout(total=10)) as r:
                r.raise_for_status()
                return await r.json()

    async def retrieve_pv_section(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """Convenience: section retrieval limited to PV guideline. Calls retrieve_section(..., guideline_type=\"pv\")."""
        return await self.retrieve_section(query, top_k=top_k, guideline_type="pv")

    async def retrieve_clinical_section(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """Convenience: section retrieval limited to clinical guideline. Calls retrieve_section(..., guideline_type=\"clinical\")."""
        return await self.retrieve_section(query, top_k=top_k, guideline_type="clinical")

    async def retrieve_section(
        self,
        query: str,
        top_k: int = 20,
        guideline_type: Optional[str] = None,
        region: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        body = {"query": query, "top_k": top_k}
        if guideline_type:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/retrieve_section", body)
        if not data.get("success"):
            return []
        return list(data.get("results", []))

    async def retrieve_entity_by_query(
        self,
        query: str,
        entity_type: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        body = {"query": query, "top_k": top_k}
        if entity_type:
            body["entity_type"] = entity_type
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/retrieve_entity_by_query", body)
        if not data.get("success"):
            return []
        return list(data.get("results", []))

    async def retrieve_subgraph(
        self,
        node_ids: List[str],
        radius: int = 2,
        max_nodes: int = 100,
    ) -> Dict[str, Any]:
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/retrieve_subgraph", {"node_ids": node_ids, "radius": radius, "max_nodes": max_nodes})
        if not data.get("success"):
            return {"nodes": [], "edges": [], "error": data.get("error")}
        return {"nodes": data.get("nodes", []), "edges": data.get("edges", [])}

    async def retrieve_entity_subgraph(
        self,
        cui: Optional[str] = None,
        query: Optional[str] = None,
        entity_type: str = "drug",
        radius: int = 2,
        max_nodes: int = 100,
        top_k_entities: int = 5,
    ) -> Dict[str, Any]:
        body = {"entity_type": entity_type, "radius": radius, "max_nodes": max_nodes, "top_k_entities": top_k_entities}
        if cui:
            body["cui"] = cui
        if query:
            body["query"] = query
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/retrieve_entity_subgraph", body)
        if not data.get("success"):
            return {"nodes": [], "edges": [], "error": data.get("error")}
        return {"nodes": data.get("nodes", []), "edges": data.get("edges", [])}

    async def retrieve_guideline_only(
        self,
        question: str,
        guideline_type: Optional[str] = None,
        top_k: int = 20,
        region: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Guideline-only: semantic search for sections by question. No subgraph."""
        body = {"question": question, "top_k": top_k}
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/retrieve_guideline", body)
        if not data.get("success"):
            return {"sections": [], "error": data.get("error")}
        return {"sections": data.get("sections", [])}

    async def retrieve_guideline_multi_query(
        self,
        queries: List[str],
        guideline_type: Optional[str] = None,
        top_k: int = 20,
        region: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Async multi-query guideline retrieval."""
        body: Dict[str, Any] = {"queries": queries, "top_k": top_k}
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        async with aiohttp.ClientSession() as session:
            try:
                data = await self._post(session, "/retrieve_guideline_multi_query", body)
            except Exception:
                return {"sections": [], "error": "multi_query_failed"}
        if not data.get("success"):
            return {"sections": [], "error": data.get("error")}
        return {"sections": data.get("sections", [])}

    async def retrieve_subgraph_by_terms_only(
        self,
        terms: List[str],
        subgraph_radius: int = 1,
        max_subgraph_nodes: int = 100,
        simplify_subgraph: bool = True,
    ) -> Dict[str, Any]:
        """Subgraph-only: API maps terms→CUI then retrieves subgraph. No guideline sections."""
        body = {
            "terms": terms,
            "subgraph_radius": subgraph_radius,
            "max_subgraph_nodes": max_subgraph_nodes,
            "simplify_subgraph": simplify_subgraph,
        }
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/retrieve_subgraph_by_terms", body)
        if not data.get("success"):
            return {"entities": [], "subgraph": {"nodes": [], "edges": []}, "error": data.get("error")}
        return {
            "entities": data.get("entities", []),
            "subgraph": data.get("subgraph", {"nodes": [], "edges": []}),
            "neo4j_used": data.get("neo4j_used"),
        }

    async def retrieve_question_context(
        self,
        question: str,
        top_k_sections: int = 20,
        top_k_entities: int = 5,
        guideline_type: Optional[str] = None,
        region: Optional[str] = None,
        scope: Optional[str] = None,
        subgraph_radius: int = 1,
        max_subgraph_nodes: int = 100,
        simplify_subgraph: bool = True,
    ) -> Dict[str, Any]:
        body = {
            "question": question,
            "top_k_sections": top_k_sections,
            "top_k_entities": top_k_entities,
            "subgraph_radius": subgraph_radius,
            "max_subgraph_nodes": max_subgraph_nodes,
            "simplify_subgraph": simplify_subgraph,
        }
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/retrieve_question_context", body)
        if not data.get("success"):
            return {"sections": [], "entities": [], "subgraph": {"nodes": [], "edges": []}, "error": data.get("error")}
        return {
            "sections": data.get("sections", []),
            "entities": data.get("entities", []),
            "subgraph": data.get("subgraph", {"nodes": [], "edges": []}),
        }

    async def retrieve_context_by_terms(
        self,
        terms: List[str],
        question: Optional[str] = None,
        guideline_type: Optional[str] = None,
        region: Optional[str] = None,
        scope: Optional[str] = None,
        top_k_sections: int = 20,
        subgraph_radius: int = 1,
        max_subgraph_nodes: int = 100,
        simplify_subgraph: bool = True,
    ) -> Dict[str, Any]:
        body = {
            "terms": terms,
            "top_k_sections": top_k_sections,
            "subgraph_radius": subgraph_radius,
            "max_subgraph_nodes": max_subgraph_nodes,
            "simplify_subgraph": simplify_subgraph,
        }
        if question is not None:
            body["question"] = question
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/retrieve_context_by_terms", body)
        if not data.get("success"):
            return {"sections": [], "entities": [], "subgraph": {"nodes": [], "edges": []}, "error": data.get("error")}
        return {
            "sections": data.get("sections", []),
            "entities": data.get("entities", []),
            "subgraph": data.get("subgraph", {"nodes": [], "edges": []}),
        }

    async def retrieve_context_by_cuis(
        self,
        cuis: List[str],
        question: Optional[str] = None,
        guideline_type: Optional[str] = None,
        region: Optional[str] = None,
        scope: Optional[str] = None,
        top_k_sections: int = 20,
        subgraph_radius: int = 1,
        max_subgraph_nodes: int = 100,
        simplify_subgraph: bool = True,
    ) -> Dict[str, Any]:
        body = {
            "cuis": cuis,
            "top_k_sections": top_k_sections,
            "subgraph_radius": subgraph_radius,
            "max_subgraph_nodes": max_subgraph_nodes,
            "simplify_subgraph": simplify_subgraph,
        }
        if question is not None:
            body["question"] = question
        if guideline_type is not None:
            body["guideline_type"] = guideline_type
        if region is not None:
            body["region"] = region
        if scope is not None:
            body["scope"] = scope
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/retrieve_context_by_cuis", body)
        if not data.get("success"):
            return {"sections": [], "entities": [], "subgraph": {"nodes": [], "edges": []}, "error": data.get("error")}
        return {
            "sections": data.get("sections", []),
            "entities": data.get("entities", []),
            "subgraph": data.get("subgraph", {"nodes": [], "edges": []}),
        }

    async def graph_coherence(self, nodes_a: List[str], nodes_b: List[str]) -> Dict[str, Any]:
        async with aiohttp.ClientSession() as session:
            data = await self._post(session, "/graph_coherence", {"nodes_a": nodes_a, "nodes_b": nodes_b})
        if not data.get("success"):
            return {"coherence_score": 0.0, "connected": False, "connected_pairs": [], "error": data.get("error")}
        return {
            "coherence_score": data.get("coherence_score", 0.0),
            "connected": data.get("connected", False),
            "connected_pairs": data.get("connected_pairs", []),
        }
