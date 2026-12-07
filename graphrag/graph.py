"""Stage 4A: knowledge graph (NetworkX; typed, directed edges + code metadata).

Edge types: CALLS, CONTAINS, IMPORTS, INHERITS.  Swap this class for a Neo4j-backed one later;
the rest of the system only uses the methods below.
"""
import networkx as nx
from dataclasses import asdict

EDGE_TYPES = ("CALLS", "CONTAINS", "IMPORTS", "INHERITS")


class CodeGraph:
    def __init__(self):
        self.g = nx.MultiDiGraph()
        self.by_name = {}

    # ---- build ----
    def add_entity(self, e):
        self.g.add_node(e.id, **asdict(e))
        self.by_name.setdefault(e.name, []).append(e.id)

    def add_edge(self, src, dst, etype, **meta):
        if src == dst or src not in self.g or dst not in self.g:
            return
        existing = self.g.get_edge_data(src, dst) or {}
        if any(d.get("type") == etype for d in existing.values()):
            return
        self.g.add_edge(src, dst, type=etype, **meta)

    # ---- lookup ----
    def node(self, nid):
        return self.g.nodes[nid]

    def has(self, nid):
        return nid in self.g

    def find(self, name):
        """Resolve a name like `add`, `Calc.add` or `calculator.py::add` to entity ids."""
        if name in self.g:
            return [name]
        hits = list(self.by_name.get(name, []))
        if not hits and "." in name:
            hits = [n for n, d in self.g.nodes(data=True) if d["qualname"] == name or d["qualname"].endswith("." + name)]
        return hits

    # ---- traversal ----
    def neighbors(self, nid, direction="in", types=("CALLS",), depth=2):
        """BFS. direction 'in' = dependents (who points at me), 'out' = dependencies.
        Returns {entity_id: (depth, edge_type)}."""
        seen, frontier = {}, [nid]
        for d in range(1, depth + 1):
            nxt = []
            for cur in frontier:
                edges = self.g.in_edges(cur, data=True) if direction == "in" else self.g.out_edges(cur, data=True)
                for u, v, data in edges:
                    other = u if direction == "in" else v
                    if data["type"] in types and other != nid and other not in seen:
                        seen[other] = (d, data["type"])
                        nxt.append(other)
            frontier = nxt
        return seen

    def impact(self, nid, depth=3):
        """Everything that (transitively) depends on `nid` via CALLS / INHERITS / IMPORTS."""
        res = self.neighbors(nid, "in", ("CALLS", "INHERITS"), depth)
        mod = self.node(nid)["file"]
        for importer, (d, _) in self.neighbors(mod, "in", ("IMPORTS",), 1).items():
            res.setdefault(importer, (d, "IMPORTS"))
        return res

    def parent_of(self, nid):
        for u, _, d in self.g.in_edges(nid, data=True):
            if d["type"] == "CONTAINS":
                return u
        return None

    # ---- export ----
    def stats(self):
        kinds, edges = {}, {}
        for _, d in self.g.nodes(data=True):
            kinds[d["type"]] = kinds.get(d["type"], 0) + 1
        for _, _, d in self.g.edges(data=True):
            edges[d["type"]] = edges.get(d["type"], 0) + 1
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(),
                "node_types": kinds, "edge_types": edges}

    def to_json(self, limit=600):
        ids = list(self.g.nodes)[:limit]
        keep = set(ids)
        nodes = [{"id": i, "label": self.g.nodes[i]["qualname"] if self.g.nodes[i]["type"] != "module" else self.g.nodes[i]["name"],
                  "type": self.g.nodes[i]["type"], "file": self.g.nodes[i]["file"],
                  "start": self.g.nodes[i]["start"], "end": self.g.nodes[i]["end"]} for i in ids]
        edges = [{"from": u, "to": v, "type": d["type"]} for u, v, d in self.g.edges(data=True) if u in keep and v in keep]
        return {"nodes": nodes, "edges": edges}
