#!/usr/bin/env python3
"""Demo: a head-direction ring recovered with a conditionally linear
dynamical system (CLDS; Geadah et al. 2025).

**Question.** A head-direction circuit holds its activity near a point on a
ring that moves with the animal's heading. No single linear system can do
that. Can a CLDS, which is linear once the heading is known, recover how the
dynamics change with heading, and how many trials does it need?

Ground truth
------------
Two latent dimensions follow the paper's synthetic experiment (Eqs. 11-12).
At heading ``theta``, activity decays at once along the radial direction and
slowly (eigenvalue 0.9) along the tangent, toward a fixed point at
``(cos(theta), sin(theta))``. Ten channels read the state out linearly with
noise. Unlike the paper, the readout does not depend on heading.

Recovery
--------
A CLDS with a periodic basis and a constant linear system are fitted to the
same trials. Latent coordinates are arbitrary, so the fit is mapped onto the
true axes through the known readout before parameters are compared. Held-out
log-likelihood needs no such mapping.

The data come from the model class being fitted. The demo shows that the
estimator works, not that CLDS suits a given recording.

Figure
------
``fig01_ring_recovery.png``: true and recovered fixed points; entries of
``A(theta)``; held-out gain over the constant system against trial count.

Reference
---------
Geadah V, Nejatbakhsh A, Lipshutz D, Pillow JW, Williams AH (2025). *Modeling
Neural Activity with Conditionally Linear Dynamical Systems.* NeurIPS 2025.
arXiv:2502.18347.

Run::

    python examples/extras/latents_clds_demo.py --show
    python examples/extras/latents_clds_demo.py --no-display
    python examples/extras/latents_clds_demo.py --export-figures

PNGs from ``--export-figures`` land under ``docs/figures/extras/latents_clds/``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

N_CHANNELS = 10
N_BINS = 100
TRIAL_COUNTS = (2, 5, 10, 20)
N_TEST_TRIALS = 20
TANGENT_EIGENVALUE = 0.9


def true_dynamics(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``A(theta)`` and ``b(theta)`` of the ring."""
    radial = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    tangent = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
    return TANGENT_EIGENVALUE * tangent[..., :, None] * tangent[..., None, :], radial


def simulate(
    n_trials: int, readout: np.ndarray, rng: np.random.Generator
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Observations and headings, one array per trial."""
    ys, headings = [], []
    for _ in range(n_trials):
        theta = rng.uniform(0, 2 * np.pi) + np.cumsum(0.5 * rng.standard_normal(N_BINS))
        A, b = true_dynamics(theta)
        x = np.empty((N_BINS, 2))
        x[0] = rng.standard_normal(2)
        for t in range(N_BINS - 1):
            x[t + 1] = A[t] @ x[t] + b[t] + 0.2 * rng.standard_normal(2)
        ys.append(x @ readout.T + 0.5 * rng.standard_normal((N_BINS, N_CHANNELS)))
        headings.append(theta)
    return ys, headings


def run_demo(
    *,
    seed: int = 20261227,
    export_figures: bool = False,
    export_dir: Path | None = None,
    visible: bool = True,
) -> dict:
    """Fit both models at each trial count and return the comparison."""
    import matplotlib.pyplot as plt

    from nstat.extras.latents.clds import (
        CLDSConfig,
        ConstantBasis,
        PeriodicBasis,
        fit_clds,
    )

    rng = np.random.default_rng(seed)
    readout = rng.standard_normal((N_CHANNELS, 2))
    ys, us = simulate(max(TRIAL_COUNTS), readout, rng)
    ys_test, us_test = simulate(N_TEST_TRIALS, readout, rng)

    print("CLDS demo: head-direction ring")
    gains = []
    for n_trials in TRIAL_COUNTS:
        fits = {
            name: fit_clds(
                ys[:n_trials], us[:n_trials], config=CLDSConfig(state_dim=2, dynamics_basis=basis)
            )
            for name, basis in (("clds", PeriodicBasis()), ("constant", ConstantBasis()))
        }
        held_out = {name: fit.log_likelihood(ys_test, us_test) for name, fit in fits.items()}
        gains.append((held_out["clds"] - held_out["constant"]) / (N_TEST_TRIALS * N_BINS))
        print(f"  {n_trials:2d} trials: held-out gain {gains[-1]:.2f} nats per bin")

    fit = fits["clds"]
    grid = np.linspace(0, 2 * np.pi, 100)
    to_true = np.linalg.pinv(readout) @ fit.emissions(grid[:1])[0][0]
    A_fit = to_true @ fit.dynamics(grid)[0] @ np.linalg.inv(to_true)
    A_true, ring = true_dynamics(grid)
    ring_fit = fit.fixed_points(grid) @ to_true.T
    A_rmse = float(np.sqrt(np.mean((A_fit - A_true) ** 2)))
    print(f"  RMS error of A(theta) at {max(TRIAL_COUNTS)} trials: {A_rmse:.3f}")

    # === FIGURE: fig01_ring_recovery.png ===
    fig, (ax_ring, ax_A, ax_gain) = plt.subplots(1, 3, figsize=(13, 4.2))
    ax_ring.plot(*ring.T, color="0.6", lw=4, label="true")
    ax_ring.plot(*ring_fit.T, color="tab:blue", lw=1.8, label="CLDS")
    ax_ring.set(
        xlabel="latent 1", ylabel="latent 2", aspect="equal",
        title=f"Fixed points, {max(TRIAL_COUNTS)} trials",
    )
    ax_ring.legend(loc="center")

    entries = ((0, 0, "tab:blue"), (0, 1, "tab:orange"), (1, 1, "tab:green"))
    for i, j, color in entries:
        ax_A.plot(np.degrees(grid), A_true[:, i, j], color=color, lw=4, alpha=0.35)
        ax_A.plot(np.degrees(grid), A_fit[:, i, j], color=color, lw=1.5, label=f"A{i + 1}{j + 1}")
    ax_A.set(
        xlabel="heading (degrees)", ylabel="entry of A", xticks=[0, 90, 180, 270, 360],
        title="Dynamics matrix: true (pale) and CLDS",
    )
    ax_A.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=8)
    ax_A.set_ylim(-0.85, 1.05)

    ax_gain.plot(TRIAL_COUNTS, gains, "o-", color="tab:blue")
    ax_gain.set(
        xlabel="training trials", ylabel="held-out gain (nats per bin)",
        xticks=TRIAL_COUNTS, title="CLDS minus constant linear system",
    )
    ax_gain.set_ylim(0, 1.15 * max(gains))
    for ax in (ax_ring, ax_A, ax_gain):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    # === END FIGURE ===

    figure_paths: list[Path] = []
    if export_figures:
        export_dir = Path(
            export_dir or REPO_ROOT / "docs" / "figures" / "extras" / "latents_clds"
        )
        export_dir.mkdir(parents=True, exist_ok=True)
        path = export_dir / "fig01_ring_recovery.png"
        fig.savefig(path, dpi=180, facecolor="w", edgecolor="none")
        figure_paths.append(path)
        print(f"  Saved: {path}")
    if visible:
        plt.show()
    else:
        plt.close("all")
    return {
        "trial_counts": TRIAL_COUNTS,
        "held_out_gain_per_bin": gains,
        "dynamics_rmse": A_rmse,
        "figure_paths": [str(p) for p in figure_paths],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Head-direction ring recovered with a CLDS.")
    parser.add_argument("--seed", type=int, default=20261227, help="Simulation seed.")
    parser.add_argument("--export-figures", action="store_true", help="Write the PNG.")
    parser.add_argument("--export-dir", type=Path, default=None, help="Override the PNG folder.")
    parser.add_argument("--show", action="store_true", help="Display the figure.")
    parser.add_argument("--no-display", action="store_true", help="Run without a display.")
    args = parser.parse_args(argv)
    if args.no_display:
        import matplotlib

        matplotlib.use("Agg")
    run_demo(
        seed=args.seed,
        export_figures=args.export_figures,
        export_dir=args.export_dir,
        visible=args.show and not args.no_display,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
