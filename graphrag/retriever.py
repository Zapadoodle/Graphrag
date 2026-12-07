"""Stage 5: hybrid retrieval = query understanding + vector search + graph traversal
-> candidate fusion -> reranking."""
import re

IMPACT_WORDS = {"affect", "affected", "impact", "break", "breaks", "modify", "change", "changes", "changing",
                "rename", "remove", "delete", "depend", "depends", "dependents", "uses", "used", "callers", "who"}
FLOW_WORDS = {"calls", "call", "flow", "trace", "does", "work", "works", "how", "happens"}
STOP = {"the", "a", "an", "of", "to", "in", "is", "are", "do", "does", "i", "my", "if", "what", "which", "how",
        "and", "or", "for", "this", "that", "it", "with", "on", "be", "can", "function", "class", "method", "parts",
        "project", "code", "file"}


def tokens(s):
    return [w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s)]


class HybridRetriever:
    def __init__(self, index, alpha=0.55, beta=0.45):
        self.ix, self.alpha, self.beta = index, alpha, beta

    # 1. query understanding
    def understand(self, query):
        words = set(tokens(query))
        anchors = []
        for m in re.findall(r"`?([A-Za-z_][\w\.]*)`?\s*\(\s*\)?|`([\w\.]+)`|([\w\-/]+\.(?:py|js|jsx|mjs))", query):
            for cand in m:
                if cand:
                    anchors += self.ix.graph.find(cand)
        for w in re.findall(r"[A-Za-z_][\w]*", query):          # bare names that exist in the graph
            if w.lower() not in STOP and len(w) > 2:
                anchors += [i for i in self.ix.graph.by_name.get(w, []) if self.ix.graph.node(i)["type"] != "module"]
        for f in self.ix.files:                                   # file names mentioned in the question
            if f.rsplit("/", 1)[-1].lower() in query.lower():
                anchors.append(f)
        anchors = list(dict.fromkeys(anchors))
        intent = "impact" if words & IMPACT_WORDS and anchors else ("flow" if words & FLOW_WORDS and anchors else "general")
        return {"anchors": anchors, "intent": intent}

    # 2-5. retrieve, expand, fuse, rerank
    def retrieve(self, query, k=8, depth=2):
        from .embeddings import get_embedder
        g, q = self.ix.graph, self.understand(query)
        vec = dict(self.ix.store.search(get_embedder().encode([query])[0], k=k))
        cand = {}

        def put(nid, vscore=0.0, gscore=0.0, why=None):
            c = cand.setdefault(nid, {"v": 0.0, "g": 0.0, "why": []})
            c["v"], c["g"] = max(c["v"], vscore), max(c["g"], gscore)
            if why and why not in c["why"]:
                c["why"].append(why)

        for nid, s in vec.items():
            put(nid, vscore=s, why="semantic match")
        seeds = list(q["anchors"]) + [n for n, _ in sorted(vec.items(), key=lambda x: -x[1])[:2]]
        for a in dict.fromkeys(seeds):
            if not g.has(a):
                continue
            is_anchor = a in q["anchors"]
            put(a, gscore=1.0 if is_anchor else 0.6, why="named in question" if is_anchor else None)
            if q["intent"] == "impact" and is_anchor:
                for n, (d, et) in g.impact(a, depth + 1).items():
                    put(n, gscore=1 / (1 + d), why=f"depends on {g.node(a)['qualname']} ({et}, depth {d})")
                for n, (d, et) in g.neighbors(a, "out", ("CALLS", "INHERITS"), 1).items():
                    put(n, gscore=0.4, why=f"{g.node(a)['qualname']} depends on it ({et})")
            else:
                for n, (d, et) in g.neighbors(a, "out", ("CALLS", "INHERITS"), depth).items():
                    put(n, gscore=0.8 / d, why=f"called by/inherited from {g.node(a)['qualname']} (depth {d})")
                for n, (d, et) in g.neighbors(a, "in", ("CALLS", "INHERITS"), 1).items():
                    put(n, gscore=0.5, why=f"calls {g.node(a)['qualname']}")
                par = g.parent_of(a)
                if par and g.node(par)["type"] == "class":
                    put(par, gscore=0.4, why="enclosing class")

        qtok = {t for t in tokens(query) if t not in STOP}
        ranked = []
        for nid, c in cand.items():
            d = g.node(nid)
            if d["type"] == "module":
                continue
            fused = self.alpha * c["v"] + self.beta * c["g"]
            name_toks = set(tokens(d["qualname"])) | set(tokens(d["file"]))
            lex = len(qtok & name_toks) / (len(qtok) or 1)        # light lexical rerank signal
            score = fused + 0.15 * lex + (0.3 if nid in q["anchors"] else 0)
            ranked.append({"id": nid, "name": d["qualname"], "type": d["type"], "file": d["file"],
                           "start": d["start"], "end": d["end"], "code": d["code"],
                           "score": round(score, 4), "vector": round(c["v"], 3), "graph": round(c["g"], 3),
                           "reasons": c["why"]})
        ranked.sort(key=lambda r: -r["score"])
        return {"query": query, "intent": q["intent"], "anchors": q["anchors"], "contexts": ranked[:k + 4]}
