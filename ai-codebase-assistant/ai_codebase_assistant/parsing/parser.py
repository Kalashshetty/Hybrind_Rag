from __future__ import annotations

import ast
import os
import re
from typing import Dict, List, Tuple

IGNORED_DIRS = {".git", "node_modules", "dist", "build"}


def _is_ignored(path: str) -> bool:
    parts = set(path.split(os.path.sep))
    return not parts.isdisjoint(IGNORED_DIRS)


class CodeChunk:
    def __init__(self, text: str, file_path: str, name: str, lang: str):
        self.text = text
        self.file_path = file_path
        self.name = name
        self.lang = lang


class CodeParser:
    """Parse repository files into logical code chunks (functions/classes/docs).

    - Uses `ast` for Python to get functions/classes and docstrings.
    - Uses regex heuristics for JS/TS/Java.
    - Includes Markdown files as chunks split by headings.
    """

    SUPPORTED = {"py", "js", "ts", "java", "md"}

    def __init__(self, repo_root: str) -> None:
        self.repo_root = repo_root

    def parse(self) -> List[CodeChunk]:
        chunks: List[CodeChunk] = []
        for root, dirs, files in os.walk(self.repo_root):
            # prune ignored dirs
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
            for f in files:
                ext = f.split(".")[-1].lower()
                if ext not in self.SUPPORTED:
                    continue
                path = os.path.join(root, f)
                rel = os.path.relpath(path, self.repo_root)
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    txt = fh.read()
                if ext == "py":
                    chunks.extend(self._parse_python(txt, rel))
                elif ext in {"js", "ts", "java"}:
                    chunks.extend(self._parse_js_like(txt, rel, ext))
                elif ext == "md":
                    chunks.extend(self._parse_md(txt, rel))
        return chunks

    def _parse_python(self, source: str, rel_path: str) -> List[CodeChunk]:
        out: List[CodeChunk] = []
        try:
            tree = ast.parse(source)
        except Exception:
            # fallback to whole file
            return [CodeChunk(source, rel_path, rel_path, "py")]

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = getattr(node, "name", "<anon>")
                start = node.lineno - 1
                end = getattr(node, "end_lineno", node.lineno)  # type: ignore
                lines = source.splitlines()
                snippet = "\n".join(lines[start:end])
                # include docstring if present
                doc = ast.get_docstring(node)
                if doc and doc not in snippet:
                    snippet = f'"""{doc}"""\n' + snippet
                out.append(CodeChunk(snippet, rel_path, name, "py"))
        if not out:
            out.append(CodeChunk(source, rel_path, rel_path, "py"))
        return out

    def _parse_js_like(self, source: str, rel_path: str, ext: str) -> List[CodeChunk]:
        out: List[CodeChunk] = []
        # heuristics to capture classes/functions
        pattern = re.compile(r"(class\s+\w+|function\s+\w+|\w+\s*=\s*\(.*?\)\s*=>)")
        matches = list(pattern.finditer(source))
        if not matches:
            return [CodeChunk(source, rel_path, rel_path, ext)]
        # naive splitting: keep until next match
        lines = source.splitlines()
        positions = [m.start() for m in matches] + [len(source)]
        for i, m in enumerate(matches):
            start = m.start()
            end = positions[i + 1]
            snippet = source[start:end]
            name = (m.group(0).split()[1] if " " in m.group(0) else m.group(0))
            out.append(CodeChunk(snippet, rel_path, name, ext))
        return out

    def _parse_md(self, source: str, rel_path: str) -> List[CodeChunk]:
        out: List[CodeChunk] = []
        parts = re.split(r"(?m)^#{1,6}\s+", source)
        for i, p in enumerate(parts):
            text = p.strip()
            if not text:
                continue
            name = f"md_chunk_{i}"
            out.append(CodeChunk(text, rel_path, name, "md"))
        return out
