#!/usr/bin/env python3
"""Static import graph of the unified distribution (AST based, no imports executed).

    python tools/dependency_graph.py [--out evidence/R1/dependency_graph.json]

Module edges are split into import-time edges and lazy (function-local) edges;
cycles are reported for import-time edges. Predecessor UCB sources are listed
separately because they are not packaged and rely on ``sys.path`` entries.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGED = ("src", "Tower/src", "OODA/src", "OODA/Hermes/src")
INTERNAL = ("elpis_unified", "elpis_tower", "elpis_ooda", "ooda_dev", "elpis_torch")


def modules(base: Path) -> dict:
    out = {}
    for path in sorted(base.rglob("*.py")):
        parts = list(path.relative_to(base).with_suffix("").parts)
        if "__pycache__" in parts:
            continue
        is_package = parts[-1] == "__init__"
        if is_package:
            parts = parts[:-1]
        out[".".join(parts)] = (path, is_package)
    return out


def imports(name: str, path: Path, is_package: bool, known: set):
    """Yield (target, lazy) for every import statement of a module.

    ``from package import submodule`` is an edge to the submodule, not to the
    package (the parent package is already being initialised at that point).
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    package = name.split(".") if is_package else name.split(".")[:-1]

    def walk(node, lazy):
        for child in ast.iter_child_nodes(node):
            inner = lazy or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(child, ast.Import):
                for alias in child.names:
                    yield alias.name, lazy
            elif isinstance(child, ast.ImportFrom):
                if child.level:
                    base = package[: len(package) - (child.level - 1)]
                    target = ".".join(base + ([child.module] if child.module else []))
                else:
                    target = child.module or ""
                for alias in child.names:
                    submodule = f"{target}.{alias.name}"
                    yield (submodule if submodule in known else target), lazy
            yield from walk(child, inner)

    yield from walk(tree, False)


def cycles(graph: dict) -> list:
    """Strongly connected components of size > 1 (Tarjan, iterative)."""
    index, low, on, stack, out, counter = {}, {}, set(), [], [], [0]
    for start in graph:
        if start in index:
            continue
        work = [(start, iter(sorted(graph[start])))]
        index[start] = low[start] = counter[0]
        counter[0] += 1
        stack.append(start)
        on.add(start)
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter[0]
                    counter[0] += 1
                    stack.append(child)
                    on.add(child)
                    work.append((child, iter(sorted(graph.get(child, ())))))
                    advanced = True
                    break
                if child in on:
                    low[node] = min(low[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    item = stack.pop()
                    on.discard(item)
                    component.append(item)
                    if item == node:
                        break
                if len(component) > 1:
                    out.append(sorted(component))
    return out


def analyze() -> dict:
    mods = {}
    for rel in PACKAGED:
        mods.update(modules(ROOT / rel))
    known = set(mods)
    edges, lazy_edges, third, stdlib = {}, {}, set(), set()
    for name, (path, is_package) in mods.items():
        eager, lazy = set(), set()
        for target, is_lazy in imports(name, path, is_package, known):
            top = target.split(".")[0]
            if top in INTERNAL:
                if target in mods and target != name:
                    (lazy if is_lazy else eager).add(target)
            elif top and top not in ("", "__future__"):
                (stdlib if top in sys.stdlib_module_names else third).add(top)
        edges[name], lazy_edges[name] = eager, lazy - eager
    package_edges = {p: sorted({t.split(".")[0] for m, ts in edges.items() if m.split(".")[0] == p
                                for t in ts | lazy_edges[m] if t.split(".")[0] != p}) for p in INTERNAL}
    ucb = {}
    for path in sorted((ROOT / "UCB" / "src").rglob("*.py")):
        rel = path.relative_to(ROOT / "UCB" / "src").with_suffix("")
        name = ".".join(rel.parts)
        ucb[name] = sorted({t for t, _ in imports(name, path, path.name == "__init__.py", set())
                            if t.split(".")[0] in ("backbone", "geometry", "temporal", "learning", "ooda_dev")})
    return {
        "modules": len(mods),
        "package_edges": package_edges,
        "package_cycles": cycles({k: set(v) for k, v in package_edges.items()}),
        "module_import_time_cycles": cycles(edges),
        "third_party": sorted(third - set(INTERNAL)),
        "stdlib": sorted(stdlib),
        "module_edges": {k: sorted(v) for k, v in edges.items() if v},
        "lazy_module_edges": {k: sorted(v) for k, v in lazy_edges.items() if v},
        "predecessor_ucb_path_imports": {k: v for k, v in ucb.items() if v},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    args = parser.parse_args()
    graph = analyze()
    text = json.dumps(graph, indent=1) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    summary = {k: graph[k] for k in ("modules", "package_edges", "package_cycles", "module_import_time_cycles",
                                      "third_party")}
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
