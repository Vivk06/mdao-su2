#!/usr/bin/env python3
"""Check that every import in ``src/mdao_su2`` points at the same or a lower layer.

The layer table is ``LAYERS`` below (see docs/manuals/code_manual.md, Layer model).
Each ``.py`` file under ``src/mdao_su2`` is scanned with ``ast``, including function-local and relative imports. An import is a
violation when its target layer is above the importer's layer, when two sibling
layer-3 packages (``records.output`` and ``records.plotting``) import each other,
when ``solver`` imports ``geometry``, or when a band ``__init__`` (``base``,
``records``, ``workflows``) imports anything from the package.

Usage::

    python tools/check_layers.py [--report]

Without ``--report`` the exit status is 1 when any violation exists; with it the
violations are printed and the exit status is 0.
"""

import argparse
import ast
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = "mdao_su2"
SOURCE = os.path.join(REPO, "src", PACKAGE)

#: Package or module -> layer number.
LAYERS = {
    "base": 0,
    "solver": 1,
    "geometry": 1,
    "config": 2,
    "records.output": 3,
    "records.plotting": 3,
    "workflows.model": 4,
    "workflows.verification": 5,
    "workflows.tasks": 6,
}

#: Band folders; their ``__init__`` holds a docstring only and imports nothing.
BANDS = frozenset({"base", "records", "workflows"})

#: Layer-4 packages that may not import one another.
SIBLINGS = frozenset({"records.output", "records.plotting"})


def node_key(parts):
    """Return the ``LAYERS`` key for module path ``parts`` below ``mdao_su2``, or ``None``.

    The longest dotted prefix of ``parts`` that is a ``LAYERS`` key wins.

    Parameters
    ----------
    parts : list of str
        Dotted module path split on ``.``, without the leading ``mdao_su2``.

    Returns
    -------
    str or None
        The matching package key, or ``None`` when the path has no layer (a module
        directly in a band ``__init__`` or the package root).
    """
    for size in range(len(parts), 0, -1):
        key = ".".join(parts[:size])
        if key in LAYERS:
            return key
    return None


def package_parts(path):
    """Return the package of ``path`` below ``src`` as a list of names, ``mdao_su2`` first."""
    rel = os.path.relpath(path, os.path.join(REPO, "src"))
    return os.path.dirname(rel).split(os.sep)


def module_parts(path):
    """Return the importer's module path below ``mdao_su2`` (``__init__`` is the package itself)."""
    rel = os.path.relpath(path, SOURCE)[: -len(".py")]
    parts = rel.split(os.sep)
    return parts[:-1] if parts[-1] == "__init__" else parts


def import_targets(tree, path):
    """Yield ``(lineno, target_parts)`` for each project import in ``tree``.

    Parameters
    ----------
    tree : ast.AST
        Parsed module.
    path : str
        File the tree came from; relative imports resolve against it.

    Yields
    ------
    tuple of (int, list of str)
        Line number and the imported module path below ``mdao_su2``.
    """
    package = package_parts(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == PACKAGE:
                    yield node.lineno, parts[1:]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)]
                parts = base + (node.module.split(".") if node.module else [])
            else:
                parts = node.module.split(".") if node.module else []
            if not parts or parts[0] != PACKAGE:
                continue
            below = parts[1:]
            if not below:
                for alias in node.names:
                    yield node.lineno, below + [alias.name]
            else:
                yield node.lineno, below


def violation(importer, target):
    """Return the reason ``importer`` may not import ``target``, or ``None`` when it may.

    Parameters
    ----------
    importer, target : str
        ``LAYERS`` keys.

    Returns
    -------
    str or None
        Short description of the broken rule.
    """
    if importer == target:
        return None
    if importer == "solver" and target == "geometry":
        return "solver imports geometry"
    if importer in SIBLINGS and target in SIBLINGS:
        return "sibling layer-3 packages import each other"
    if LAYERS[target] > LAYERS[importer]:
        return f"L{LAYERS[importer]} imports L{LAYERS[target]}"
    return None


def scan():
    """Return every violation under ``src/mdao_su2`` as sorted ``(path, lineno, text)`` tuples."""
    found = []
    for root, _dirs, files in os.walk(SOURCE):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            with open(path, encoding="utf-8") as handle:
                tree = ast.parse(handle.read(), filename=path)
            parts = module_parts(path)
            importer = node_key(parts)
            rel = os.path.relpath(path, REPO)
            if importer is None:
                if len(parts) == 1 and parts[0] in BANDS:
                    for lineno, target in import_targets(tree, path):
                        found.append((rel, lineno, f"band __init__ imports {'.'.join(target)}"))
                continue
            for lineno, parts in import_targets(tree, path):
                target = node_key(parts)
                if target is None:
                    continue
                reason = violation(importer, target)
                if reason:
                    found.append((rel, lineno, f"{importer} -> {target}: {reason}"))
    return sorted(found)


def main(argv=None):
    """Print the violations; exit 1 on any unless ``--report`` is given."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--report", action="store_true", help="print violations and exit 0")
    args = parser.parse_args(argv)
    found = scan()
    for rel, lineno, text in found:
        print(f"{rel}:{lineno}: {text}")
    print(f"{len(found)} layer violation(s)")
    return 0 if args.report or not found else 1


if __name__ == "__main__":
    sys.exit(main())
