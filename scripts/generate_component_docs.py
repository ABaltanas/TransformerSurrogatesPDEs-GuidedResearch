#!/usr/bin/env python3
"""Generate and verify auto-synced DI component tables in doc/architecture/*/components.md.

Uses Python's standard-library ``ast`` module so ``src/`` acts as the Single Source
of Truth for all concrete injectable strategies without requiring heavy runtime
dependencies (such as PyTorch) during documentation checks.

Usage:
------
# Regenerate the auto-generated tables inside all three components.md files:
python scripts/generate_component_docs.py --write

# Verify that components.md files are strictly in sync with src/ (CI / pytest):
python scripts/generate_component_docs.py --check
"""

import argparse
import ast
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BEGIN_MARKER = "<!-- BEGIN AUTO-GENERATED COMPONENT CATALOG -->"
END_MARKER = "<!-- END AUTO-GENERATED COMPONENT CATALOG -->"


@dataclass(frozen=True)
class ComponentSpec:
    """Metadata extracted via AST for a single concrete component class."""

    name: str
    role: str
    submodule: str
    signature: str
    summary: str
    source_path: Path


@dataclass(frozen=True)
class EngineDocTarget:
    """Mapping between a subsystem package under src/ and its components.md file."""

    engine_name: str
    src_dir: Path
    doc_path: Path
    role_order: Tuple[str, ...]
    standalone_roles: Dict[str, str]


ENGINE_TARGETS: Tuple[EngineDocTarget, ...] = (
    EngineDocTarget(
        engine_name="DatasetEngine",
        src_dir=PROJECT_ROOT / "src" / "data",
        doc_path=PROJECT_ROOT / "doc" / "architecture" / "data_engine" / "components.md",
        role_order=(
            "FormatImporter",
            "PhysicalSetup",
            "DatasetModeler",
            "DatasetSplitter",
            "DatasetNormalizer",
            "FormatExporter",
        ),
        standalone_roles={
            "DatasetSplitter": "DatasetSplitter",
            "DatasetNormalizer": "DatasetNormalizer",
        },
    ),
    EngineDocTarget(
        engine_name="TrainingEngine",
        src_dir=PROJECT_ROOT / "src" / "training",
        doc_path=PROJECT_ROOT / "doc" / "architecture" / "training_engine" / "components.md",
        role_order=(
            "ModelWrapper",
            "BatchLoader",
            "LossEngine",
            "Optimizer",
            "LRPolicy",
            "Budget",
            "LRReductionTrigger",
            "KillSwitch",
            "RollbackWeightSafeguard",
            "SafeguardPolicy",
            "CheckpointHandler",
            "TelemetryLogger",
        ),
        standalone_roles={
            "OptimizerFactory": "Optimizer",
            "Lion": "Optimizer",
            "SequentialLRScheduler": "Optimizer",
            "LRSchedulerStage": "Optimizer",
            "RollbackWeightSafeguard": "RollbackWeightSafeguard",
        },
    ),
    EngineDocTarget(
        engine_name="EvaluationEngine",
        src_dir=PROJECT_ROOT / "src" / "evaluation",
        doc_path=PROJECT_ROOT / "doc" / "architecture" / "evaluation_engine" / "components.md",
        role_order=(
            "InferenceRunner",
            "Denormalizer",
            "PhysicalMetricsCalculator",
            "FeasibilityValidator",
            "BenchmarkProfiler",
            "ReportExporter",
            "TrainingHistoryAnalyzer",
        ),
        standalone_roles={},
    ),
)


def _first_docstring_sentence(node: ast.ClassDef) -> str:
    """Return a clean one-line summary from a class docstring."""
    raw = ast.get_docstring(node) or ""
    first_para = raw.strip().split("\n\n", 1)[0]
    cleaned = " ".join(line.strip() for line in first_para.splitlines()).strip()
    if len(cleaned) > 140:
        cleaned = cleaned[:137].rstrip() + "..."
    return cleaned.replace("|", "\\|") or "—"


def _extract_signature(node: ast.ClassDef) -> str:
    """Extract a concise constructor or factory ``create`` parameter list."""
    target_fn: Optional[ast.FunctionDef] = None
    is_factory = False
    for item in node.body:
        if isinstance(item, ast.FunctionDef) and item.name == "__init__":
            target_fn = item
            break
    if target_fn is None:
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "create":
                target_fn = item
                is_factory = True
                break
    if target_fn is None:
        return "()"

    args = target_fn.args
    parts: List[str] = []
    pos_args = list(args.posonlyargs) + list(args.args)
    if pos_args and pos_args[0].arg in {"self", "cls"}:
        pos_args = pos_args[1:]

    num_defaults = len(args.defaults)
    default_offset = len(pos_args) - num_defaults
    for idx, arg in enumerate(pos_args):
        if idx >= default_offset:
            default_val = ast.unparse(args.defaults[idx - default_offset])
            parts.append(f"{arg.arg}={default_val}")
        else:
            parts.append(arg.arg)

    if args.vararg is not None:
        parts.append(f"*{args.vararg.arg}")
    for kw_arg, kw_default in zip(args.kwonlyargs, args.kw_defaults):
        if kw_default is not None:
            parts.append(f"{kw_arg.arg}={ast.unparse(kw_default)}")
        else:
            parts.append(kw_arg.arg)
    if args.kwarg is not None:
        parts.append(f"**{args.kwarg.arg}")

    sig = f"({', '.join(parts)})"
    if is_factory:
        sig = f".create{sig}"
    return sig.replace("|", "\\|")


def _is_abstract_class(node: ast.ClassDef, base_names: Sequence[str]) -> bool:
    """Return True if class inherits directly from ABC or declares @abstractmethod."""
    if "ABC" in base_names:
        return True
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            for dec in item.decorator_list:
                dec_name = ast.unparse(dec)
                if dec_name.endswith("abstractmethod"):
                    return True
    return False


def _base_name(expr: ast.expr) -> str:
    """Extract the bare identifier from a base-class AST expression."""
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ast.unparse(expr)


def discover_components(target: EngineDocTarget) -> List[ComponentSpec]:
    """Discover all concrete injectable classes in ``target.src_dir`` via AST.

    Parameters
    ----------
    target : EngineDocTarget
        Subsystem target describing ``src_dir`` and role ordering.

    Returns
    -------
    List[ComponentSpec]
        Ordered list of discovered concrete component specifications.
    """
    class_bases: Dict[str, List[str]] = {}
    class_nodes: Dict[str, Tuple[ast.ClassDef, Path]] = {}

    for py_path in sorted(target.src_dir.rglob("*.py")):
        if py_path.name == "__init__.py":
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                bases = [_base_name(b) for b in node.bases]
                class_bases[node.name] = bases
                class_nodes[node.name] = (node, py_path)

    known_roles: Set[str] = set(target.role_order)

    def resolve_role(cls_name: str, visited: Optional[Set[str]] = None) -> Optional[str]:
        if cls_name in target.standalone_roles:
            return target.standalone_roles[cls_name]
        seen = visited or set()
        if cls_name in seen:
            return None
        seen.add(cls_name)
        for base in class_bases.get(cls_name, ()):
            if base in known_roles:
                return base
            anc = resolve_role(base, seen)
            if anc is not None:
                return anc
        return None

    specs: List[ComponentSpec] = []
    for cls_name, (node, py_path) in class_nodes.items():
        bases = class_bases[cls_name]
        if _is_abstract_class(node, bases) and cls_name not in target.standalone_roles:
            continue
        role = resolve_role(cls_name)
        if role is None:
            continue

        rel_mod = py_path.relative_to(PROJECT_ROOT).with_suffix("")
        mod_parts = list(rel_mod.parts)
        # Group wrappers/* under src.training.wrappers for clean namespace display
        if len(mod_parts) >= 4 and mod_parts[2] == "wrappers":
            submodule = ".".join(mod_parts[:3])
        else:
            submodule = ".".join(mod_parts)

        specs.append(
            ComponentSpec(
                name=cls_name,
                role=role,
                submodule=submodule,
                signature=_extract_signature(node),
                summary=_first_docstring_sentence(node),
                source_path=py_path,
            )
        )

    role_rank = {r: i for i, r in enumerate(target.role_order)}
    specs.sort(key=lambda s: (role_rank.get(s.role, 999), s.name))
    return specs


def render_catalog_markdown(target: EngineDocTarget) -> str:
    """Render the Markdown table block for all concrete strategies in a subsystem."""
    specs = discover_components(target)
    lines = [
        BEGIN_MARKER,
        "<!-- Auto-generated from `src/` via `python scripts/generate_component_docs.py --write`. Do not edit manually. -->",
        "",
        "| Role / Interface | Implementation | Submodule | Signature | Summary |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for spec in specs:
        rel_link = os.path.relpath(spec.source_path, start=target.doc_path.parent)
        lines.append(
            f"| `{spec.role}` | [`{spec.name}`]({rel_link}) | `{spec.submodule}` "
            f"| `{spec.signature}` | {spec.summary} |"
        )
    lines.append("")
    lines.append(END_MARKER)
    return "\n".join(lines)


def update_or_check_file(target: EngineDocTarget, write: bool) -> bool:
    """Update or verify the auto-generated block inside ``target.doc_path``.

    Parameters
    ----------
    target : EngineDocTarget
        Target subsystem documentation specification.
    write : bool
        If True, rewrites ``target.doc_path`` in place when out of sync.

    Returns
    -------
    bool
        True if the file is already in sync (or successfully written), False on drift in check mode.
    """
    content = target.doc_path.read_text(encoding="utf-8")
    if BEGIN_MARKER not in content or END_MARKER not in content:
        raise ValueError(
            f"Missing auto-generation markers in {target.doc_path.relative_to(PROJECT_ROOT)}."
        )

    start_idx = content.index(BEGIN_MARKER)
    end_idx = content.index(END_MARKER) + len(END_MARKER)
    expected_block = render_catalog_markdown(target)
    updated_content = content[:start_idx] + expected_block + content[end_idx:]

    if updated_content == content:
        return True

    if write:
        target.doc_path.write_text(updated_content, encoding="utf-8")
        return True
    return False


def check_all_component_docs() -> List[Path]:
    """Return list of components.md paths that are out of sync with ``src/``."""
    out_of_sync: List[Path] = []
    for target in ENGINE_TARGETS:
        if not update_or_check_file(target, write=False):
            out_of_sync.append(target.doc_path)
    return out_of_sync


def main() -> None:
    """CLI entry point for generating or checking components.md catalogs."""
    parser = argparse.ArgumentParser(
        description="Generate or verify auto-synced component tables in doc/architecture/*/components.md."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--write",
        action="store_true",
        help="Regenerate auto-synced tables in all components.md files from src/.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify all components.md files are in sync with src/ (exits 1 on drift).",
    )
    args = parser.parse_args()

    if args.write:
        for target in ENGINE_TARGETS:
            update_or_check_file(target, write=True)
            print(f"Synced {target.doc_path.relative_to(PROJECT_ROOT)}")
        return

    out_of_sync = check_all_component_docs()
    if out_of_sync:
        print("ERROR: Component catalogs out of sync with src/:", file=sys.stderr)
        for path in out_of_sync:
            print(f"  - {path.relative_to(PROJECT_ROOT)}", file=sys.stderr)
        print(
            "Run 'python scripts/generate_component_docs.py --write' to regenerate.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("OK: All components.md catalogs are strictly in sync with src/.")


if __name__ == "__main__":
    main()
