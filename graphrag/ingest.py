"""Stage 2: ingestion & preprocessing (validation, language detection, filtering)."""
import os, shutil, subprocess, zipfile
from pathlib import Path

LANG_BY_EXT = {".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript"}
IGNORE_DIRS = {".git", "node_modules", "__pycache__", "venv", ".venv", "env", "dist", "build",
               ".idea", ".vscode", ".mypy_cache", ".pytest_cache", "site-packages"}
MAX_FILE_BYTES = 500_000


def collect_files(root):
    """Walk `root`; return [(relpath, language, text)] with normalised line endings."""
    root = Path(root)
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS and not d.startswith(".")]
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            lang = LANG_BY_EXT.get(p.suffix.lower())
            if not lang or p.stat().st_size > MAX_FILE_BYTES:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            out.append((p.relative_to(root).as_posix(), lang, text.replace("\r\n", "\n")))
    return out


def _reset(dest):
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def from_zip(fileobj, dest):
    dest = _reset(dest)
    root = dest.resolve()
    with zipfile.ZipFile(fileobj) as z:
        for m in z.infolist():
            try:  # zip-slip guard
                (root / m.filename).resolve().relative_to(root)
            except ValueError:
                raise ValueError("Unsafe path in zip: " + m.filename)
        z.extractall(dest)
    return _single_root(dest)


def from_github(url, dest):
    if not url.startswith(("https://github.com/", "git@github.com:")):
        raise ValueError("Only github.com URLs are supported")
    dest = _reset(dest)
    r = subprocess.run(["git", "clone", "--depth", "1", url, str(dest / "repo")],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError("git clone failed: " + r.stderr.strip()[-300:])
    return dest / "repo"


def from_local(path):
    p = Path(path).expanduser().resolve()
    if not p.is_dir():
        raise ValueError(f"Not a directory: {p}")
    return p


def _single_root(dest):
    items = [i for i in Path(dest).iterdir() if not i.name.startswith("__MACOSX")]
    return items[0] if len(items) == 1 and items[0].is_dir() else Path(dest)
