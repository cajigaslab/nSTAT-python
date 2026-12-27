"""Drift guards for ``docs/extras/*.md`` help files.

Two contracts:

1. Every ``nstat.extras.<subpackage>.<module>.py`` bridge must have a
   matching ``docs/extras/<subpackage>_<module>.md`` help file (where
   ``_bridge`` suffix is stripped to match the doc naming convention).
2. Every help file must be referenced in ``docs/extras.rst``'s toctree
   so it actually renders into the published Sphinx site.

Together these catch the bug class where a new bridge ships but no
human-readable docs are added — the Sphinx auto-summary stub renders
parameter signatures but no narrative usage guide, install command, or
gotchas.
"""
from __future__ import annotations

from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
EXTRAS_DOCS_DIR = REPO_ROOT / "docs" / "extras"
EXTRAS_RST = REPO_ROOT / "docs" / "extras.rst"
EXTRAS_PKG = REPO_ROOT / "nstat" / "extras"


# Map: bridge module stem → expected docs filename stem (without .md).
# When a module's natural doc name differs from its filename (e.g.,
# nemos_bridge.py → validation_nemos), declare the mapping here.
EXPECTED_DOC_STEM_FOR_BRIDGE = {
    "neo": "interop_neo",
    "pynapple": "interop_pynapple",
    "nwb": "interop_nwb",
    "nemos_bridge": "validation_nemos",
    "pykalman_bridge": "validation_pykalman",
    "statsmodels_bridge": "validation_statsmodels",
    "nitime_bridge": "validation_nitime",
    "spike_distances": "metrics_spike_distances",
    "dynamax": "em_dynamax",
    "dynamax_bridge": "em_dynamax",
    "matlab_rng": "matlab_rng",
    "continuous_cif": "continuous_cif",
    "clusterless_bridge": "decoding_clusterless",
    "place_field_decoder": "decoding_place_field",
    # nstat.extras.spatial — pure-core modules + optional bridges all
    # share one help file (docs/extras/spatial_point_processes.md).
    "lgcp": "spatial_point_processes",
    "spatial_gof": "spatial_point_processes",
    "marked_gof": "spatial_point_processes",
    "basis": "spatial_point_processes",
    "hawkes_bridge": "spatial_point_processes",
    "dpp_bridge": "spatial_point_processes",
    "wave_analysis": "spatial_point_processes",
    "mark_gof": "spatial_point_processes",
    "residuals": "spatial_point_processes",
    "bartlett": "spatial_point_processes",
    "cluster_cox": "spatial_point_processes",
    "inference": "spatial_point_processes",
    "gibbs": "spatial_point_processes",
    "hawkes_em": "spatial_point_processes",
    "sbm_hawkes": "spatial_point_processes",
    # spatiotemporal additions (v16 STPP tier)
    "st_intensity": "spatial_point_processes",
    "spatiotemporal_gof": "spatial_point_processes",
    "spatial_hawkes": "spatial_point_processes",
    "lgcp_st": "spatial_point_processes",
    "cox_hawkes": "spatial_point_processes",
    "modulated_renewal": "spatial_point_processes",
    # latents/
    "gpfa_bridge": "latents_gpfa",
    "clds": "latents_clds",
}


def _bridge_modules() -> list[Path]:
    """All concrete bridge modules under nstat/extras/, excluding helpers."""
    return [
        p for p in EXTRAS_PKG.rglob("*.py")
        if p.name != "__init__.py" and not p.stem.startswith("_")
    ]


def test_every_bridge_has_a_help_file() -> None:
    """For each concrete extras bridge, ``docs/extras/<stem>.md`` exists."""
    missing: list[tuple[str, str]] = []
    for bridge in _bridge_modules():
        expected = EXPECTED_DOC_STEM_FOR_BRIDGE.get(bridge.stem)
        if expected is None:
            missing.append((str(bridge.relative_to(REPO_ROOT)), "(unmapped)"))
            continue
        doc_path = EXTRAS_DOCS_DIR / f"{expected}.md"
        if not doc_path.exists():
            missing.append(
                (
                    str(bridge.relative_to(REPO_ROOT)),
                    str(doc_path.relative_to(REPO_ROOT)),
                )
            )
    assert not missing, (
        f"Extras bridges without a docs/extras/*.md help file: {missing}. "
        f"Either add the help file or update EXPECTED_DOC_STEM_FOR_BRIDGE "
        f"in this test."
    )


def test_every_help_file_is_in_extras_rst_toctree() -> None:
    """Every ``docs/extras/*.md`` must be referenced in ``docs/extras.rst``.

    Sphinx will silently skip an orphan .md file — it builds but doesn't
    appear in the nav, which defeats the purpose of writing the help.
    """
    if not EXTRAS_RST.exists():
        pytest.skip("docs/extras.rst not present")

    rst_text = EXTRAS_RST.read_text(encoding="utf-8")
    orphans: list[str] = []
    for help_md in EXTRAS_DOCS_DIR.glob("*.md"):
        # The toctree entry uses ``extras/<stem>`` (no extension).
        toctree_entry = f"extras/{help_md.stem}"
        if toctree_entry not in rst_text:
            orphans.append(str(help_md.relative_to(REPO_ROOT)))
    assert not orphans, (
        f"docs/extras/*.md files not in docs/extras.rst toctree: "
        f"{orphans}.  Add ``extras/<stem>`` lines to the toctree."
    )


def test_extras_summary_html_exists_and_is_self_contained() -> None:
    """``docs/extras_summary.html`` ships as a self-contained landing page
    (embedded CSS, no Sphinx wrap) via ``html_extra_path`` in conf.py.

    Contract:
    - File exists.
    - References every shipped bridge subpackage at least once.
    - Is registered in docs/conf.py's html_extra_path.
    """
    summary = REPO_ROOT / "docs" / "extras_summary.html"
    assert summary.exists(), "docs/extras_summary.html missing"

    text = summary.read_text(encoding="utf-8")
    # Every shipped bridge must appear somewhere on the page.
    REQUIRED_BRIDGES = (
        "nstat.extras.interop.neo",
        "nstat.extras.interop.pynapple",
        "nstat.extras.interop.nwb",
        "nstat.extras.validation.nemos_bridge",
        "nstat.extras.validation.pykalman_bridge",
        "nstat.extras.validation.statsmodels_bridge",
        "nstat.extras.metrics.spike_distances",
        "nstat.extras.em.dynamax_bridge",
        "nstat.extras.decoding.clusterless_bridge",
        "nstat.extras.decoding.place_field_decoder",
        "nstat.extras.spatial",
        "nstat.extras.latents.gpfa_bridge",
        "nstat.extras.continuous_cif",
        "nstat.extras.matlab_rng",
    )
    missing = [b for b in REQUIRED_BRIDGES if b not in text]
    assert not missing, (
        f"extras_summary.html is missing references to: {missing}. "
        f"Add a bridge-card for each new shipped bridge."
    )

    # Sphinx must be configured to copy it into the build root.
    conf = (REPO_ROOT / "docs" / "conf.py").read_text(encoding="utf-8")
    assert "extras_summary.html" in conf, (
        "docs/conf.py must list extras_summary.html under html_extra_path "
        "so Sphinx copies it into the published Pages site."
    )


def test_paper_examples_gallery_html_exists_and_covers_every_manifest_entry() -> None:
    """``docs/paper_examples_gallery.html`` ships as a self-contained
    showcase of every paper-example entry in
    ``examples/paper/manifest.yml``.  Auto-generated by
    ``tools/paper_examples/build_gallery.py``; lives in
    ``html_extra_path`` so the page publishes under the site root.
    """
    import yaml

    showcase = REPO_ROOT / "docs" / "paper_examples_gallery.html"
    assert showcase.exists(), "docs/paper_examples_gallery.html missing"

    text = showcase.read_text(encoding="utf-8")
    manifest_path = REPO_ROOT / "examples" / "paper" / "manifest.yml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    for row in manifest.get("examples", []):
        example_id = row["example_id"]
        assert f'id="{example_id}"' in text, (
            f"paper_examples_gallery.html missing section anchor #{example_id}"
        )
        for fig in row["figure_files"]:
            rel = fig.replace("docs/", "", 1)
            assert rel in text, (
                f"paper_examples_gallery.html missing inline figure src for {rel}"
            )

    conf = (REPO_ROOT / "docs" / "conf.py").read_text(encoding="utf-8")
    assert "paper_examples_gallery.html" in conf, (
        "docs/conf.py must list paper_examples_gallery.html under "
        "html_extra_path so Sphinx copies it into the published Pages site."
    )


def test_notebooks_gallery_html_exists_and_covers_every_manifest_entry() -> None:
    """``docs/notebooks_gallery.html`` ships as a self-contained showcase
    of every notebook entry in
    ``tools/notebook_build/notebook_manifest.yml``.  Auto-generated by
    ``tools/paper_examples/build_gallery.py``; lives in ``html_extra_path``
    so the page publishes under the site root.
    """
    import yaml

    showcase = REPO_ROOT / "docs" / "notebooks_gallery.html"
    assert showcase.exists(), "docs/notebooks_gallery.html missing"

    text = showcase.read_text(encoding="utf-8")
    manifest_path = REPO_ROOT / "tools" / "notebook_build" / "notebook_manifest.yml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    for row in manifest.get("notebooks", []):
        topic = row["topic"]
        assert f'id="{topic}"' in text, (
            f"notebooks_gallery.html missing section anchor #{topic}"
        )

    descriptions_path = (
        REPO_ROOT / "tools" / "notebook_build" / "notebook_descriptions.yml"
    )
    assert descriptions_path.exists(), (
        "tools/notebook_build/notebook_descriptions.yml missing — "
        "notebooks_gallery.html depends on it for per-figure prose."
    )
    descriptions = yaml.safe_load(descriptions_path.read_text(encoding="utf-8")) or {}
    described_topics = {row["topic"] for row in descriptions.get("notebooks", [])}
    manifest_topics = {row["topic"] for row in manifest.get("notebooks", [])}
    assert described_topics == manifest_topics, (
        "notebook_descriptions.yml topics must match notebook_manifest.yml "
        "exactly. Manifest − described = "
        f"{sorted(manifest_topics - described_topics)}; "
        f"described − manifest = {sorted(described_topics - manifest_topics)}"
    )

    conf = (REPO_ROOT / "docs" / "conf.py").read_text(encoding="utf-8")
    assert "notebooks_gallery.html" in conf, (
        "docs/conf.py must list notebooks_gallery.html under "
        "html_extra_path so Sphinx copies it into the published Pages site."
    )


def test_extras_gallery_html_exists_and_covers_every_manifest_entry() -> None:
    """``docs/extras_gallery.html`` ships as a self-contained showcase of
    every ``examples/extras/*_demo.py`` entry in
    ``examples/extras/manifest.yml``.  Auto-generated by
    ``tools/extras_build/build_extras_gallery.py``; lives in
    ``html_extra_path`` so the page publishes under the site root.
    """
    import yaml

    showcase = REPO_ROOT / "docs" / "extras_gallery.html"
    assert showcase.exists(), "docs/extras_gallery.html missing"

    text = showcase.read_text(encoding="utf-8")
    manifest_path = REPO_ROOT / "examples" / "extras" / "manifest.yml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    manifest_demo_ids = {row["demo_id"] for row in manifest.get("extras", [])}
    for demo_id in manifest_demo_ids:
        assert f'id="{demo_id}"' in text, (
            f"extras_gallery.html missing section anchor #{demo_id}"
        )

    descriptions_path = (
        REPO_ROOT / "tools" / "extras_build" / "extras_descriptions.yml"
    )
    assert descriptions_path.exists(), (
        "tools/extras_build/extras_descriptions.yml missing — "
        "extras_gallery.html depends on it for per-figure prose."
    )
    descriptions = yaml.safe_load(descriptions_path.read_text(encoding="utf-8")) or {}
    described_demo_ids = {row["demo_id"] for row in descriptions.get("extras", [])}
    assert described_demo_ids == manifest_demo_ids, (
        "extras_descriptions.yml demo_ids must match examples/extras/manifest.yml "
        "exactly. Manifest − described = "
        f"{sorted(manifest_demo_ids - described_demo_ids)}; "
        f"described − manifest = {sorted(described_demo_ids - manifest_demo_ids)}"
    )

    conf = (REPO_ROOT / "docs" / "conf.py").read_text(encoding="utf-8")
    assert "extras_gallery.html" in conf, (
        "docs/conf.py must list extras_gallery.html under "
        "html_extra_path so Sphinx copies it into the published Pages site."
    )


def test_extras_gallery_embeds_code_snippets_for_marked_figures():
    """At least one figure in the extras gallery shows a code snippet.

    Verifies the new "extract and embed" pipeline produced output —
    catches the case where the extractor silently returned None for
    every figure (e.g., due to a marker convention change).
    """
    html_path = REPO_ROOT / "docs" / "extras_gallery.html"
    text = html_path.read_text(encoding="utf-8")
    # The new details block opens with this exact class
    assert 'class="code-detail"' in text, (
        "extras_gallery.html should embed code snippets for at least one figure"
        " (look for `class=\"code-detail\"` blocks). If you removed the marker"
        " convention, update this test or the gallery template."
    )


def test_paper_examples_gallery_embeds_code_snippets_for_marked_figures():
    """At least one figure in the paper-examples gallery shows a code snippet."""
    html_path = REPO_ROOT / "docs" / "paper_examples_gallery.html"
    text = html_path.read_text(encoding="utf-8")
    assert 'class="code-detail"' in text, (
        "paper_examples_gallery.html should embed code snippets for at least one figure"
    )


def test_galleries_index_html_links_each_category_page() -> None:
    """``docs/galleries.html`` is the landing page linking the per-category
    galleries; must reference paper-examples, notebooks, and extras galleries.
    """
    landing = REPO_ROOT / "docs" / "galleries.html"
    assert landing.exists(), "docs/galleries.html missing"
    text = landing.read_text(encoding="utf-8")
    assert "paper_examples_gallery.html" in text, (
        "galleries.html must link to paper_examples_gallery.html"
    )
    assert "notebooks_gallery.html" in text, (
        "galleries.html must link to notebooks_gallery.html"
    )
    assert "extras_gallery.html" in text, (
        "galleries.html must link to extras_gallery.html"
    )
    conf = (REPO_ROOT / "docs" / "conf.py").read_text(encoding="utf-8")
    assert "galleries.html" in conf, (
        "docs/conf.py must list galleries.html under html_extra_path."
    )


def test_readme_links_to_extras_summary_html() -> None:
    """The README's Related Python projects section must surface the
    visual summary page so users can find it from the GitHub landing.
    """
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "extras_summary.html" in readme, (
        "README.md must link to extras_summary.html in the "
        "'Related Python projects' section."
    )


def test_readme_helpfiles_table_lists_every_extras_doc() -> None:
    """The README's ``nstat.extras`` helpfiles table must link every
    ``docs/extras/*.md`` file.

    Guards against the drift class where a new bridge ships a help file
    (and gets added to ``docs/extras.rst``) but nobody adds the
    corresponding row to the README's landing-page table, leaving it
    undiscoverable from the GitHub repo view.
    """
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    doc_stems = sorted(p.stem for p in EXTRAS_DOCS_DIR.glob("*.md"))
    missing = [
        stem for stem in doc_stems if f"docs/extras/{stem}.md" not in readme
    ]
    assert not missing, (
        f"README.md's 'nstat.extras helpfiles' table is missing rows "
        f"linking to: {missing}. Add a table row for each."
    )


def test_every_help_file_links_to_its_example_script() -> None:
    """Each help file must link to the corresponding example script.

    Keeps the docs and the demos paired — when a bridge evolves, the
    example and the help file evolve together.
    """
    # Map: doc stem → expected example script stem.
    DOC_TO_EXAMPLE = {
        "interop_neo": "interop_neo_demo",
        "interop_pynapple": "interop_pynapple_demo",
        "interop_nwb": "interop_nwb_demo",
        "validation_nemos": "validation_nemos_demo",
        "validation_pykalman": "validation_pykalman_demo",
        "validation_statsmodels": "validation_statsmodels_demo",
        "metrics_spike_distances": "metrics_spike_distances_demo",
        "em_dynamax": "em_dynamax_demo",
        "decoding_clusterless": "decoding_clusterless_demo",
        "decoding_place_field": "decoding_place_field_demo",
        "latents_gpfa": "latents_gpfa_demo",
        "latents_clds": "latents_clds_demo",
    }
    missing_links: list[tuple[str, str]] = []
    for doc_stem, example_stem in DOC_TO_EXAMPLE.items():
        doc_path = EXTRAS_DOCS_DIR / f"{doc_stem}.md"
        if not doc_path.exists():
            continue
        text = doc_path.read_text(encoding="utf-8")
        if f"examples/extras/{example_stem}.py" not in text:
            missing_links.append((doc_stem, example_stem))
    assert not missing_links, (
        f"Help files missing a reference to their example script: "
        f"{missing_links}.  Each docs/extras/X.md should link to "
        f"examples/extras/<corresponding>_demo.py."
    )
