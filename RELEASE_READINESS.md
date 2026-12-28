# Release Readiness — next-version plan

> Working / pre-tag doc. Tracks what's queued for the **next** release
> and a few one-time chores that survive across releases. When the
> maintainer is ready to cut a tag, copy the relevant "What's in scope"
> section into `RELEASE_NOTES.md`, bump the four version-bearing files,
> and run `make release-check`.
>
> _Last refresh: 2026-12-28 — post v0.7.0._
>
> **Current state:** v0.7.0 (2026-12-27) is the latest release. It is
> tagged, published on GitHub and PyPI, and version-synced across
> `pyproject.toml`, `CITATION.cff`, `docs/conf.py`, `AGENT_GUIDE.md` and
> `RELEASE_NOTES.md`.

## PyPI publishing — operational

`v0.4.1` shipped the OIDC Trusted-Publisher pattern
(`.github/workflows/publish.yml`), and releases since then
auto-publish on tag push. The one-time PyPI account /
Trusted-Publisher / `pypi` GitHub-Environment configuration is **done** —
no further setup needed. The workflow asserts `git tag ==
pyproject.toml version` at build time, so a forgotten version bump
cannot ship.

## Next release

No scope is recorded here yet. The v0.4.6 documentation items that used to be listed
here (glossary links, `00_getting_started.ipynb`, the notebook ↔ concepts
crosswalk) shipped in v0.4.6.

## Queued methods (no version assigned)

These live in `nstat.extras`, each with its own opt-dep group where it needs
one. Check upstream code and its license before starting.

- **Tier 3.2 — NPNR**: Bayesian nonparametric (non-)renewal point
  processes (variational GP). Complements the marked time-rescaling test
  from Tier 1.1 by directly characterizing the rescaled-ISI structure
  the test only checks.
- **Tier 3.3 — GP-based GLM coupling/history filters**: nonparametric
  filter inference.

See [`parity/methods_roadmap.md`](parity/methods_roadmap.md) for the
full rationale and references.

## Standing release checklist

When ready to tag, follow the same flow used since v0.4.1:

1. Merge queued PRs to `main` in dependency order.
2. Bump versions to the new value in **all four files**:
   - `pyproject.toml` → `version = "X.Y.Z"`
   - `CITATION.cff` → `version: "X.Y.Z"` and `date-released: "YYYY-MM-DD"`
   - `docs/conf.py` → `release = "X.Y.Z"`
   - `AGENT_GUIDE.md` → `Package version: X.Y.Z.` and `Updated:` line.
3. Add a `## vX.Y.Z — <date>` section at the top of `RELEASE_NOTES.md`.
4. Add a top-of-list entry to `docs/changes/whats_new.html` that links to
   the new `RELEASE_NOTES.md` section. (Releases up to v0.4.6 had their own
   `docs/changes/<date>-vX.Y.Z-<slug>.html` page; later ones do not.)
5. Update the README and `docs/extras/` pages for any new or changed API.
6. Run `make release-check` (= `ci-green-check + version-check +
   freshness-check + test + docs-strict + regen + notebooks-check`).
   Locally a few unrelated env-mismatch failures may show — fine to tag
   based on green CI.
7. Open PR, merge to `main`.
8. `git tag vX.Y.Z <merge-sha>` and `git push origin vX.Y.Z`. The
   `publish.yml` workflow auto-uploads to PyPI. If the GitHub
   environment requires approval, click "Approve" on the Actions run.
9. After merge, `deploy-docs.yml` is **manual** (as of v0.4.5 CI
   conservation): trigger it from the Actions tab so the new release's
   docs go live on GitHub Pages.
10. Verify: `pip index versions nstat-toolbox`, plus `curl -sI` against
    a representative new page on the live docs site.

## Out of scope / tracked elsewhere

- **Multi-restart selection + EM hardening** (Tier 0.3 + 0.3 follow-ups):
  shipped in v0.4.0 / v0.4.2.
- **Friendly intro page**: live at `intro.html` (v0.4.0 / refreshed
  v0.4.5 with concepts + tutorials cards).
- **Concepts learning track + tutorials**: shipped in v0.4.4.
- **Internal-curriculum scrub**: shipped in v0.4.5.
- **GitHub Actions Node 20 → Node 24 bumps**: shipped in v0.4.5
  follow-up (`actions/checkout@v6`, `setup-python@v6`,
  `upload-artifact@v7`, etc.). Removes the deprecation warning that
  GitHub will enforce on 2026-09-16.
- **`_lazywhere` local-test failures**: resolved in v0.4.1 by pinning
  `statsmodels>=0.15`.
