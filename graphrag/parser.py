"""Stage 3 (structural pipeline): Tree-sitter parsing -> entities + raw relationships.

Uses Tree-sitter for Python and JavaScript. If tree-sitter isn't installed, Python falls back
to the stdlib `ast` module so the project still runs.
"""
import ast
from dataclasses import dataclass, field

MAX_CODE_CHARS = 6000


@dataclass
class Entity:
    id: str
    name: str
    qualname: str
    type: str          # module | class | function | method
    file: str
    start: int
    end: int
    code: str
    language: str
    parent: str = None


@dataclass
class ParseResult:
    entities: list = field(default_factory=list)
    calls: list = field(default_factory=list)      # (caller_id, callee_name, line)
    imports: list = field(default_factory=list)    # (module_id, module_string)
    inherits: list = field(default_factory=list)   # (class_id, base_name)


_PARSERS = {}


def _ts_parser(lang):
    if lang in _PARSERS:
        return _PARSERS[lang]
    parser = None
    try:
        from tree_sitter import Language, Parser
        mod = __import__("tree_sitter_python" if lang == "python" else "tree_sitter_javascript")
        language = Language(mod.language())
        try:
            parser = Parser(language)
        except TypeError:  # older py-tree-sitter
            parser = Parser()
            parser.set_language(language)
    except Exception:
        parser = None
    _PARSERS[lang] = parser
    return parser


def tree_sitter_available(lang="python"):
    return _ts_parser(lang) is not None


class _Ctx:
    def __init__(self, relpath, lang, src_bytes):
        self.file, self.lang, self.src = relpath, lang, src_bytes
        self.lines = src_bytes.decode("utf8", "replace").split("\n")
        self.res = ParseResult()
        self.module = Entity(relpath, relpath.rsplit("/", 1)[-1], relpath, "module", relpath,
                             1, len(self.lines), "", lang)
        self.res.entities.append(self.module)
        self.stack = [self.module]

    def text(self, node):
        return self.src[node.start_byte:node.end_byte].decode("utf8", "replace")

    def add(self, etype, name, start, end):
        parent = self.stack[-1]
        qual = name if parent.type == "module" else f"{parent.qualname}.{name}"
        code = "\n".join(self.lines[start - 1:end])[:MAX_CODE_CHARS]
        ent = Entity(f"{self.file}::{qual}", name, qual, etype, self.file, start, end, code,
                     self.lang, parent.id)
        self.res.entities.append(ent)
        return ent

    @property
    def cur(self):
        return self.stack[-1]


def _last(name):
    return name.replace("?.", ".").split(".")[-1].strip()


def _from_import_target(base, name):
    """Join a `from` import base (`..pkg`, `.`, `..`) with an imported name."""
    if not base:
        return name
    return base + ("." if base.strip(".") else "") + name


# ---------------- Tree-sitter: Python ----------------
def _walk_py(n, c):
    t = n.type
    if t == "class_definition":
        ent = c.add("class", c.text(n.child_by_field_name("name")), n.start_point[0] + 1, n.end_point[0] + 1)
        sup = n.child_by_field_name("superclasses")
        if sup is not None:
            for ch in sup.named_children:
                if ch.type in ("identifier", "attribute"):
                    c.res.inherits.append((ent.id, _last(c.text(ch))))
        c.stack.append(ent)
        for ch in n.children:
            _walk_py(ch, c)
        c.stack.pop()
        return
    if t == "function_definition":
        kind = "method" if c.cur.type == "class" else "function"
        ent = c.add(kind, c.text(n.child_by_field_name("name")), n.start_point[0] + 1, n.end_point[0] + 1)
        c.stack.append(ent)
        for ch in n.children:
            _walk_py(ch, c)
        c.stack.pop()
        return
    if t == "call":
        fn = n.child_by_field_name("function")
        if fn is not None and fn.type in ("identifier", "attribute"):
            c.res.calls.append((c.cur.id, _last(c.text(fn)), n.start_point[0] + 1))
    elif t == "import_statement":
        for ch in n.named_children:
            node = ch.child_by_field_name("name") if ch.type == "aliased_import" else ch
            if node is not None and node.type == "dotted_name":
                c.res.imports.append((c.module.id, c.text(node)))
    elif t == "import_from_statement":
        mod = n.child_by_field_name("module_name")
        if mod is not None:
            base = c.text(mod)
            c.res.imports.append((c.module.id, base))
            for nm in n.children_by_field_name("name"):  # `from . import utils`
                node = nm.child_by_field_name("name") if nm.type == "aliased_import" else nm
                if node is not None:
                    c.res.imports.append((c.module.id, _from_import_target(base, c.text(node))))
    for ch in n.children:
        _walk_py(ch, c)


# ---------------- Tree-sitter: JavaScript ----------------
_JS_FUNCS = ("arrow_function", "function_expression", "function")


def _walk_js(n, c):
    t = n.type
    if t == "class_declaration":
        ent = c.add("class", c.text(n.child_by_field_name("name")), n.start_point[0] + 1, n.end_point[0] + 1)
        for ch in n.children:
            if ch.type == "class_heritage":
                for x in ch.named_children:
                    if x.type in ("identifier", "member_expression"):
                        c.res.inherits.append((ent.id, _last(c.text(x))))
        c.stack.append(ent)
        for ch in n.children:
            _walk_js(ch, c)
        c.stack.pop()
        return
    if t in ("function_declaration", "method_definition", "generator_function_declaration"):
        nm = n.child_by_field_name("name")
        if nm is not None:
            kind = "method" if t == "method_definition" else "function"
            ent = c.add(kind, c.text(nm), n.start_point[0] + 1, n.end_point[0] + 1)
            c.stack.append(ent)
            for ch in n.children:
                _walk_js(ch, c)
            c.stack.pop()
            return
    if t == "variable_declarator":
        val, nm = n.child_by_field_name("value"), n.child_by_field_name("name")
        if val is not None and nm is not None and val.type in _JS_FUNCS and nm.type == "identifier":
            ent = c.add("function", c.text(nm), n.start_point[0] + 1, n.end_point[0] + 1)
            c.stack.append(ent)
            for ch in n.children:
                _walk_js(ch, c)
            c.stack.pop()
            return
    if t == "call_expression":
        fn = n.child_by_field_name("function")
        if fn is not None:
            name = None
            if fn.type == "identifier":
                name = c.text(fn)
            elif fn.type == "member_expression":
                prop = fn.child_by_field_name("property")
                name = c.text(prop) if prop is not None else None
            if name == "require":
                args = n.child_by_field_name("arguments")
                if args is not None and args.named_children and args.named_children[0].type == "string":
                    c.res.imports.append((c.module.id, c.text(args.named_children[0]).strip("'\"`")))
            elif name:
                c.res.calls.append((c.cur.id, name, n.start_point[0] + 1))
    elif t in ("import_statement", "export_statement"):
        src = n.child_by_field_name("source")
        if src is not None:
            c.res.imports.append((c.module.id, c.text(src).strip("'\"`")))
    for ch in n.children:
        _walk_js(ch, c)


# ---------------- Fallback: stdlib ast (Python only) ----------------
def _walk_ast(node, c):
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, ast.ClassDef):
            ent = c.add("class", ch.name, ch.lineno, getattr(ch, "end_lineno", ch.lineno))
            for b in ch.bases:
                if isinstance(b, (ast.Name, ast.Attribute)):
                    c.res.inherits.append((ent.id, b.id if isinstance(b, ast.Name) else b.attr))
            c.stack.append(ent); _walk_ast(ch, c); c.stack.pop()
        elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "method" if c.cur.type == "class" else "function"
            ent = c.add(kind, ch.name, ch.lineno, getattr(ch, "end_lineno", ch.lineno))
            c.stack.append(ent); _walk_ast(ch, c); c.stack.pop()
        else:
            if isinstance(ch, ast.Call):
                f = ch.func
                if isinstance(f, ast.Name):
                    c.res.calls.append((c.cur.id, f.id, ch.lineno))
                elif isinstance(f, ast.Attribute):
                    c.res.calls.append((c.cur.id, f.attr, ch.lineno))
            elif isinstance(ch, ast.Import):
                for a in ch.names:
                    c.res.imports.append((c.module.id, a.name))
            elif isinstance(ch, ast.ImportFrom):
                base = "." * (ch.level or 0) + (ch.module or "")
                c.res.imports.append((c.module.id, base))
                for a in ch.names:
                    c.res.imports.append((c.module.id, _from_import_target(base, a.name)))
            _walk_ast(ch, c)


def parse_file(relpath, language, text):
    c = _Ctx(relpath, language, text.encode("utf8"))
    parser = _ts_parser(language)
    try:
        if parser is not None:
            root = parser.parse(c.src).root_node
            (_walk_py if language == "python" else _walk_js)(root, c)
        elif language == "python":
            _walk_ast(ast.parse(text), c)
    except SyntaxError:
        pass
    return c.res
