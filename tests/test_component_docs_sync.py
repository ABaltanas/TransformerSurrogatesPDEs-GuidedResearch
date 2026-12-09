"""Verify that doc/architecture/*/components.md catalogs stay strictly in sync with src/."""

from scripts.generate_component_docs import check_all_component_docs


def test_component_docs_in_sync_with_src() -> None:
    """Fail if any concrete injectable component in src/ drifts from components.md."""
    out_of_sync = check_all_component_docs()
    assert out_of_sync == [], (
        "Component catalogs are out of sync with src/: "
        f"{[str(p) for p in out_of_sync]}. "
        "Run 'python scripts/generate_component_docs.py --write' to regenerate."
    )
