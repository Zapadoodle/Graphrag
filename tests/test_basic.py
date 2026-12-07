import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from graphrag import ingest
from graphrag.pipeline import Index
from graphrag.retriever import HybridRetriever

SAMPLE = pathlib.Path(__file__).resolve().parents[1] / "sample_project"


def build():
    ix = Index()
    ix.build(ingest.collect_files(SAMPLE))
    return ix


def edges(ix, t):
    return {(u, v) for u, v, d in ix.graph.g.edges(data=True) if d["type"] == t}


def test_calls_and_imports():
    ix = build()
    assert ("main.py::main", "calculator.py::add") in edges(ix, "CALLS")
    assert ("main.py::main", "utils.py::format_result") in edges(ix, "CALLS")
    assert ("main.py", "calculator.py") in edges(ix, "IMPORTS")


def test_contains_and_inherits():
    ix = build()
    assert ("calculator.py", "calculator.py::add") in edges(ix, "CONTAINS")
    assert ("calculator.py::Calculator", "calculator.py::BaseCalculator") in edges(ix, "INHERITS")


def test_impact_of_add():
    ix = build()
    affected = set(ix.graph.impact("calculator.py::add", 3))
    assert {"main.py::main", "report.py::monthly_report", "calculator.py::BaseCalculator.run"} <= affected


def test_hybrid_retrieval_impact_intent():
    ix = build()
    res = HybridRetriever(ix).retrieve("If I modify the add() function, which parts could be affected?")
    assert res["intent"] == "impact"
    names = [c["name"] for c in res["contexts"]]
    assert "add" in names and "main" in names and "monthly_report" in names
