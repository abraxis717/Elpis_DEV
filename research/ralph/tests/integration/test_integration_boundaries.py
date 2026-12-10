"""Import and call boundaries between RALPH and the Tower (R9E, BN-C19 static part).

* No module under ``elpis_tower`` imports ``ralph`` (the baseline Tower needs no RALPH; smoke_r3
  imports every Tower submodule).
* No module under ``ralph`` imports torch or ``elpis_tower``; numpy appears only in the float64
  backend ``bunnynet/numerical.py``.
* The shadow contract never calls a Session method, never assigns a Session attribute and never
  names ``query``, ``control`` or ``commit_gate``.
* Importing the RALPH stack loads neither torch, the Tower nor numpy.
* Neither the package nor these tests change ``sys.path``.
"""
import ast
import os
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
SRC = RALPH / "src" / "ralph"
TOWER = RALPH.parent / "pytorch" / "src" / "elpis_tower"
CONTRACT = [SRC / "integration" / "tower_contract.py", SRC / "integration" / "tower_shadow.py"]
FORBIDDEN_ATTRS = {"query", "control", "commit_gate", "check", "select", "consume", "ingest", "seal_archive",
                   "scroll_archive", "close", "typed_commit", "plan_admission", "_committed", "carry"}


def imported_roots(path: pathlib.Path) -> set:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


class Boundaries(unittest.TestCase):
    def test_the_tower_never_imports_ralph(self):
        files = sorted(TOWER.rglob("*.py"))
        self.assertGreater(len(files), 50)
        for f in files:
            with self.subTest(file=f.relative_to(TOWER).as_posix()):
                self.assertNotIn("ralph", imported_roots(f))

    def test_ralph_never_imports_torch_or_the_tower(self):
        for f in sorted(SRC.rglob("*.py")):
            roots = imported_roots(f)
            with self.subTest(file=f.relative_to(SRC).as_posix()):
                self.assertFalse(roots & {"torch", "elpis_tower", "elpis_torch", "ersa"})
                if f.relative_to(SRC).as_posix() != "bunnynet/numerical.py":
                    self.assertNotIn("numpy", roots)

    def test_the_shadow_contract_makes_no_session_calls(self):
        for f in CONTRACT:
            tree = ast.parse(f.read_text(), str(f))
            for node in ast.walk(tree):
                where = f"{f.name}:{getattr(node, 'lineno', '?')}"
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(root_name(node.func.value), "session", where)
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, FORBIDDEN_ATTRS, where)
                if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                    targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
                    for t in targets:
                        if isinstance(t, (ast.Attribute, ast.Subscript)):
                            self.assertNotEqual(root_name(t), "session", where)
                if isinstance(node, ast.keyword):
                    self.assertNotEqual(node.arg, "control", where)

    def test_importing_ralph_loads_no_torch_tower_or_numpy(self):
        code = ("import sys, ralph, ralph.bunnynet, ralph.controller, ralph.decision, ralph.evidence, ralph.scenarios, "
                "ralph.integration.tower_contract, ralph.integration.tower_shadow; "
                "print(sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'elpis_tower', 'numpy')))")
        env = dict(os.environ, PYTHONPATH=str(RALPH / "src"), PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=RALPH, env=env, capture_output=True, text=True,
                              timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "[]")

    def test_no_sys_path_changes(self):
        for f in sorted(SRC.rglob("*.py")) + sorted(HERE.glob("*.py")):
            for node in ast.walk(ast.parse(f.read_text(), str(f))):
                if isinstance(node, ast.Attribute) and node.attr == "path" and root_name(node) == "sys":
                    self.fail(f"{f.name}:{node.lineno} touches the interpreter search path")


if __name__ == "__main__":
    unittest.main()
