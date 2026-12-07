# GraphRAG: Structure-Aware RAG for Codebases

Understands a codebase through the **relationships** between modules, classes and functions
(CALLS, CONTAINS, IMPORTS, INHERITS) and combines graph traversal with semantic search to retrieve better context.

```
Codebase (ZIP / GitHub / local) -> ingest -> Tree-sitter (AST)
   |- structural: entities + relations -> NetworkX knowledge graph
   '- semantic: code chunks -> 384-D embeddings -> ChromaDB
Query -> understanding -> vector search + graph traversal -> fusion -> rerank -> LLM answer -> UI
```

## Run it

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # optional: add ANTHROPIC_API_KEY for LLM answers
python app.py                     # open http://127.0.0.1:5000
```

Click **Index bundled sample project**, then ask:
*"If I modify the add() function, which parts of my project could be affected?"*
Click graph nodes to explore callers, callees and impact.

Run tests: `pip install pytest && pytest -q`

## Layout

| File | Role |
|---|---|
| `graphrag/ingest.py` | ZIP (zip-slip safe) / GitHub / local ingestion, language detection, filtering |
| `graphrag/parser.py` | Tree-sitter parsing for Python + JavaScript (stdlib `ast` fallback for Python) |
| `graphrag/graph.py` | NetworkX typed, directed knowledge graph; traversal + impact analysis |
| `graphrag/embeddings.py` | sentence-transformers (all-MiniLM-L6-v2, 384-D) with hashing fallback |
| `graphrag/vectorstore.py` | ChromaDB (numpy fallback) |
| `graphrag/pipeline.py` | Builds graph + vector index; resolves imports, calls, inheritance |
| `graphrag/retriever.py` | Query understanding, vector search, graph expansion, score fusion, reranking |
| `graphrag/llm.py` | Grounded answers via Anthropic API; extractive graph-based answer without a key |
| `app.py`, `templates/index.html` | Flask API + UI (Q&A, graph view, entity explorer) |

## How retrieval works

1. **Understand**: find entity names/files in the question (`add()`), classify intent (impact / flow / general).
2. **Vector search** over function/class chunks.
3. **Graph expansion** from anchors: for impact questions follow incoming CALLS/INHERITS/IMPORTS; otherwise callees, callers, enclosing class.
4. **Fusion**: `0.55 * vector + 0.45 * graph proximity`, plus a lexical/anchor rerank bonus.
5. **Answer** from retrieved code + relationships, with `file:line` references.

## Limitations (honest notes)

- Call resolution is name-based (same file -> imported files -> unique name). Ambiguous names are skipped rather than guessed; dynamic calls, reflection and runtime behavior are not detected.
- Languages: Python and JavaScript only. Add one by writing a `_walk_<lang>` in `parser.py`.
- First run downloads the embedding model (~90 MB). Without it, a hashing fallback keeps the app working but gives weaker semantic matching.
- Neo4j: implement the `CodeGraph` methods against Neo4j to migrate.
