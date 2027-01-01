"""The package's layers: a module imports only from its own layer and those before it, and never inside a function."""

import ast
from pathlib import Path

import legofmt

ROOT = Path(legofmt.__file__).parent
# The order of legofmt/__init__.py's map. A file of legacy/ belongs to the file whose ``# legacy`` line calls it.
LAYERS = ["numerics", "rng", "optimizers", "data.struct", "geometry", "compat", "data", "config_checks", "config",
          "trainable", "base", "cfm", "multiplicity", "metrics", "main", "viz"]


def _imports(node) -> set:
    """Returns the ``legofmt`` modules that the import statements below ``node`` name, without the package's name."""
    found = {f"{n.module}.{a.name}" for n in ast.walk(node) if isinstance(n, ast.ImportFrom) and n.level == 0
             for a in n.names if n.module.split(".")[0] == "legofmt"}
    return {name.removeprefix("legofmt.") for name in found}


def _layer(module: str) -> int:
    """Returns the place in LAYERS of the longest layer name that ``module`` starts with."""
    return max((len(name), i) for i, name in enumerate(LAYERS) if f"{module}.".startswith(f"{name}."))[1]


def _files() -> dict:
    """Returns every module of the package, by dotted name, with its syntax tree."""
    return {".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__"): ast.parse(p.read_text())
            for p in ROOT.rglob("*.py") if p != ROOT / "__init__.py"}


def test_a_module_imports_only_from_its_own_layer_and_the_ones_before_it() -> None:
    wrong = [f"{name} imports {other}" for name, tree in _files().items() if not name.startswith("legacy")
             for other in _imports(tree) if not other.startswith("legacy") and _layer(other) > _layer(name)]
    assert not wrong, "\n".join(wrong)


def test_no_module_imports_the_package_inside_a_function() -> None:
    """Such an import hides a cycle."""
    lazy = [f"{name}: {node.name} imports {other}" for name, tree in _files().items() for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for other in _imports(node)]
    assert not lazy, "\n".join(lazy)
