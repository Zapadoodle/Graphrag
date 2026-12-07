"""Index pipeline: files -> parse -> knowledge graph + vector index."""
import posixpath, time
from .parser import parse_file, tree_sitter_available
from .graph import CodeGraph
from .embeddings import get_embedder
from .vectorstore import VectorStore


JS_EXTS = (".js", ".jsx", ".mjs")
JS_INDEXES = ("index.js", "index.jsx", "index.mjs")


def _candidate_paths(base, exts, index_names=()):
    if posixpath.splitext(base)[1] in exts:
        return [base]
    return [base + e for e in exts] + [posixpath.join(base, n) for n in index_names]


def resolve_module(from_file, modstr, files):
    """Map an import string to a file in the project (or None for external libs)."""
    if modstr.startswith("/"):                                                                # project-root style
        base = posixpath.normpath(modstr.lstrip("/"))
        cands = _candidate_paths(base, JS_EXTS + (".py",), JS_INDEXES)
    elif modstr.startswith(("./", "../")):                                                    # JS relative
        base = posixpath.normpath(posixpath.join(posixpath.dirname(from_file), modstr))
        cands = _candidate_paths(base, JS_EXTS + (".py",), JS_INDEXES)
    elif from_file.endswith(JS_EXTS):                                                         # JS bare specifier
        cands = _candidate_paths(modstr, JS_EXTS, JS_INDEXES)
    elif modstr.startswith("."):                                                              # Python relative
        dots = len(modstr) - len(modstr.lstrip("."))
        d = posixpath.dirname(from_file)
        for _ in range(dots - 1):
            d = posixpath.dirname(d)
        rest = modstr.lstrip(".").replace(".", "/")
        base = posixpath.join(d, rest) if rest else d
        cands = _candidate_paths(base, (".py",), ("__init__.py",))
    else:                                                                                     # Python absolute
        base = modstr.replace(".", "/")
        cands = _candidate_paths(base, (".py",), ("__init__.py",))
    for c in cands:
        if c in files:
            return c
    for f in files:  # suffix match (project root differs from import root)
        if any(f == c or f.endswith("/" + c) for c in cands):
            return f
    return None


class Index:
    def __init__(self):
        self.graph = CodeGraph()
        self.store = VectorStore()
        self.files = {}
        self.info = {}

    def build(self, files):
        t0 = time.time()
        emb = get_embedder()
        self.graph, self.files = CodeGraph(), {p: t for p, _, t in files}
        results = [parse_file(p, l, t) for p, l, t in files]

        for r in results:                                   # nodes + CONTAINS
            for e in r.entities:
                self.graph.add_entity(e)
        for r in results:
            for e in r.entities:
                if e.parent:
                    self.graph.add_edge(e.parent, e.id, "CONTAINS")

        paths = set(self.files)
        imported = {}                                       # file -> set(imported files)
        for r in results:                                   # IMPORTS
            for mod_id, mstr in r.imports:
                tgt = resolve_module(mod_id, mstr, paths)
                if tgt and tgt != mod_id:
                    self.graph.add_edge(mod_id, tgt, "IMPORTS", module=mstr)
                    imported.setdefault(mod_id, set()).add(tgt)

        for r in results:                                   # INHERITS
            for cid, base in r.inherits:
                tgt = self._pick(base, self.graph.node(cid)["file"], imported, kinds=("class",))
                if tgt:
                    self.graph.add_edge(cid, tgt, "INHERITS")

        for r in results:                                   # CALLS
            for caller, name, line in r.calls:
                tgt = self._pick(name, self.graph.node(caller)["file"], imported, kinds=("function", "method", "class"))
                if tgt:
                    self.graph.add_edge(caller, tgt, "CALLS", line=line)

        self._embed(emb)
        self.info = {"files": len(files), "seconds": round(time.time() - t0, 2),
                     "parser": "tree-sitter" if tree_sitter_available("python") else "python-ast (fallback)",
                     "embedder": emb.name, "vector_store": self.store.backend, **self.graph.stats()}
        return self.info

    def _pick(self, name, from_file, imported, kinds):
        cands = [i for i in self.graph.by_name.get(name, []) if self.graph.node(i)["type"] in kinds]
        if not cands:
            return None
        same = [c for c in cands if self.graph.node(c)["file"] == from_file]
        if same:
            return same[0]
        imp = [c for c in cands if self.graph.node(c)["file"] in imported.get(from_file, ())]
        if imp:
            return imp[0]
        return cands[0] if len(cands) == 1 else None      # ambiguous -> skip rather than guess

    def _embed(self, emb):
        ids, docs, metas = [], [], []
        for nid, d in self.graph.g.nodes(data=True):
            if d["type"] == "module":
                continue
            ids.append(nid)
            docs.append(f"{d['type']} {d['qualname']} in {d['file']}\n{d['code'][:2000]}")
            metas.append({"name": d["name"], "type": d["type"], "file": d["file"], "start": d["start"], "end": d["end"]})
        self.store.reset()
        if ids:
            self.store.add(ids, emb.encode(docs), docs, metas)
