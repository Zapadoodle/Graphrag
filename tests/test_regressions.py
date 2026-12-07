import io, pathlib, sys, zipfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pytest

from graphrag import ingest
from graphrag.parser import parse_file, tree_sitter_available
from graphrag.pipeline import Index, resolve_module


def test_js_import_with_explicit_extension_and_index_file():
    files = {"src/a.js", "src/b.js", "src/components/index.js"}
    assert resolve_module("src/a.js", "./b.js", files) == "src/b.js"
    assert resolve_module("src/a.js", "./components", files) == "src/components/index.js"


def test_python_parent_package_import():
    res = parse_file("pkg/sub/a.py", "python", "from .. import x\nfrom ..models import User\n")
    assert ("pkg/sub/a.py", "..x") in res.imports
    assert ("pkg/sub/a.py", "..models.User") in res.imports

    ix = Index()
    ix.build([("pkg/sub/a.py", "python", "from .. import x\nx()\n"),
              ("pkg/x.py", "python", "def x():\n    return 1\n")])
    edges = {(u, v) for u, v, d in ix.graph.g.edges(data=True) if d["type"] == "IMPORTS"}
    assert ("pkg/sub/a.py", "pkg/x.py") in edges


def test_js_reexports_create_import_edges():
    if not tree_sitter_available("javascript"):
        pytest.skip("tree-sitter-javascript not installed")
    res = parse_file("a.js", "javascript", "export * from './x.js';\nexport { y } from './y.js';\n")
    assert ("a.js", "./x.js") in res.imports
    assert ("a.js", "./y.js") in res.imports


def test_zip_slip_is_rejected(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.txt", "x")
    buf.seek(0)
    with pytest.raises(ValueError):
        ingest.from_zip(buf, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_safe_zip_extracts_single_root(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("proj/a.py", "x = 1\n")
    buf.seek(0)
    root = ingest.from_zip(buf, tmp_path / "out")
    assert (root / "a.py").is_file()
