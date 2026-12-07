"""Flask backend + UI for GraphRAG (codebase Q&A, navigation, dependency exploration, impact analysis)."""
import os, tempfile
from pathlib import Path
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()
from graphrag import ingest
from graphrag.pipeline import Index
from graphrag.retriever import HybridRetriever
from graphrag.llm import answer

BASE = Path(__file__).parent
WORK = Path(tempfile.gettempdir()) / "graphrag_workspace"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
STATE = {"index": None}


def _index_dir(root):
    files = ingest.collect_files(root)
    if not files:
        raise ValueError("No supported source files (.py, .js, .jsx, .mjs) found.")
    ix = Index()
    info = ix.build(files)
    STATE["index"] = ix
    return info


def _need_index():
    if STATE["index"] is None:
        return None, (jsonify(error="Index a codebase first."), 400)
    return STATE["index"], None


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/index")
def api_index():
    try:
        if "zip" in request.files:
            root = ingest.from_zip(request.files["zip"].stream, WORK / "zip")
        else:
            body = request.get_json(silent=True) or {}
            if body.get("github_url"):
                root = ingest.from_github(body["github_url"].strip(), WORK / "github")
            elif body.get("path"):
                root = ingest.from_local(body["path"])
            elif body.get("sample"):
                root = BASE / "sample_project"
            else:
                return jsonify(error="Provide a zip, github_url, path or sample."), 400
        return jsonify(info=_index_dir(root))
    except Exception as e:
        return jsonify(error=f"{type(e).__name__}: {e}"), 400


@app.get("/api/graph")
def api_graph():
    ix, err = _need_index()
    return err if err else jsonify(ix.graph.to_json())


@app.get("/api/entities")
def api_entities():
    ix, err = _need_index()
    if err:
        return err
    return jsonify([{"id": n, "name": d["qualname"], "type": d["type"], "file": d["file"], "start": d["start"]}
                    for n, d in ix.graph.g.nodes(data=True) if d["type"] != "module"])


@app.get("/api/entity")
def api_entity():
    """Code navigation + dependency exploration for one entity (?id=...)."""
    ix, err = _need_index()
    if err:
        return err
    nid = request.args.get("id", "")
    if not ix.graph.has(nid):
        return jsonify(error="Unknown entity"), 404
    g = ix.graph
    fmt = lambda m: [{"id": k, "name": g.node(k)["qualname"], "file": g.node(k)["file"], "depth": v[0], "edge": v[1]} for k, v in m.items()]
    return jsonify(entity=dict(g.node(nid)),
                   callers=fmt(g.neighbors(nid, "in", ("CALLS",), 1)),
                   callees=fmt(g.neighbors(nid, "out", ("CALLS",), 1)),
                   impact=fmt(g.impact(nid, 3)),
                   inherits=fmt(g.neighbors(nid, "out", ("INHERITS",), 3)))


@app.post("/api/query")
def api_query():
    ix, err = _need_index()
    if err:
        return err
    q = (request.get_json(silent=True) or {}).get("query", "").strip()
    if not q:
        return jsonify(error="Empty question"), 400
    res = HybridRetriever(ix).retrieve(q)
    return jsonify(retrieval=res, answer=answer(q, res))


@app.get("/api/status")
def api_status():
    ix = STATE["index"]
    return jsonify(indexed=ix is not None, info=ix.info if ix else None, llm=bool(os.getenv("ANTHROPIC_API_KEY")))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", 5000)), debug=False)
