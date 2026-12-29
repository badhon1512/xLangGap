"""Single entry point: ``langgap <group> <command> [args...]``.

Every command is a module of the package (``langgap.<group>.<command>``) and keeps its own argument parser, so
``langgap <group> <command> --help`` shows its options. Commands run from the repository root (see
``langgap.paths``), because configs and data paths are given relative to it; set LANGGAP_NO_CHDIR=1 to keep the
current directory.

    langgap list                        all commands, by group
    langgap train --data ... --config   alias for ``langgap models classifier``
    langgap stats bootstrap_gaps main_cg
"""
from __future__ import annotations

import os
import pkgutil
import runpy
import sys
from importlib import import_module

import langgap
from langgap.paths import REPO_ROOT

GROUPS = ["data", "tokenizers", "models", "classical", "translation", "cluster", "stats", "analysis", "paper", "core"]
ALIASES = {"train": ("models", "classifier")}


def _commands(group: str) -> list[str]:
    pkg = import_module(f"langgap.{group}")
    return sorted(m.name for m in pkgutil.iter_modules(pkg.__path__) if not m.name.startswith("_"))


def _doc_line(group: str, name: str) -> str:
    path = os.path.join(os.path.dirname(langgap.__file__), group, f"{name}.py")
    try:
        import ast
        with open(path, encoding="utf-8") as fh:
            doc = ast.get_docstring(ast.parse(fh.read())) or ""
    except (OSError, SyntaxError):
        doc = ""
    return doc.strip().splitlines()[0][:90] if doc.strip() else ""


def _source(group: str, name: str) -> str:
    path = os.path.join(os.path.dirname(langgap.__file__), group, f"{name}.py")
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


def _doc(group: str, name: str) -> str:
    import ast
    try:
        return (ast.get_docstring(ast.parse(_source(group, name))) or "").strip()
    except SyntaxError:
        return ""


def _has_parser(group: str, name: str) -> bool:
    return "argparse" in _source(group, name)


def _usage() -> str:
    lines = [__doc__.strip(), "", "groups: " + ", ".join(GROUPS), "aliases: train -> models classifier",
             "", "repository root: " + str(REPO_ROOT)]
    return "\n".join(lines)


def _list(groups: list[str]) -> None:
    for g in groups:
        doc = (import_module(f"langgap.{g}").__doc__ or "").strip()
        print(f"\n{g}: {doc}")
        for name in _commands(g):
            print(f"  {name:38s} {_doc_line(g, name)}")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(_usage())
        return
    if argv[0] in ("-V", "--version"):
        print(f"langgap {langgap.__version__}")
        return
    if argv[0] == "list":
        _list([g for g in argv[1:]] or GROUPS)
        return
    if argv[0] in ALIASES:
        group, name = ALIASES[argv[0]]
        rest = argv[1:]
    else:
        group = argv[0]
        if group not in GROUPS:
            sys.exit(f"unknown group {group!r}; groups: {', '.join(GROUPS)}")
        if len(argv) < 2 or argv[1] in ("-h", "--help"):
            _list([group])
            return
        name = argv[1].replace("-", "_")
        rest = argv[2:]
        if name not in _commands(group):
            sys.exit(f"unknown command {group} {name!r}; see `langgap list {group}`")
    if ("-h" in rest or "--help" in rest) and not _has_parser(group, name):
        # commands without an argument parser would run in full on --help; show their description instead
        print(_doc(group, name) or f"langgap {group} {name}: no description")
        return
    if not os.environ.get("LANGGAP_NO_CHDIR"):
        os.chdir(REPO_ROOT)
    sys.argv = [f"langgap {group} {name}", *rest]
    runpy.run_module(f"langgap.{group}.{name}", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
