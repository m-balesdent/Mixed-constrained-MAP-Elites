"""Single MAP-Elites example with mixed variables, 2 features, and 2 constraints.

This example is intentionally small and shows the full API in one place.

Problem setup
-------------
- Continuous variables : x, y
- Discrete variable    : n (ordered integer)
- Categorical variable : mode
- Features (QD axes)   : f1, f2  (2 features)
- Constraints          : g1, g2  (2 inequality constraints, feasible when <= 0)
- Objective            : minimized scalar value

It also demonstrates:
- saving a QD-map snapshot to JSON
- hot-starting a new run from a pre-saved QD map (initial_archive)
- choosing a colormap for QD map plots (``cmap``)
- periodic checkpoint saving to disk (to keep results if a long run is interrupted)

Run from the repository root:
    python3 examples/mixed_qd_example.py
"""

from __future__ import annotations

import os
import sys

# Allow running this file directly from the repository without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from qd import ArchiveSnapshot, Categorical, Continuous, Integer, MAPElites


def evaluate(genome):
    """Evaluate one candidate solution.

    The optimizer calls this function for every candidate genome.

    Args:
        genome: Dictionary with the decision variables:
            - "x"    (float): continuous variable
            - "y"    (float): continuous variable
            - "n"    (int):   discrete ordered variable
            - "mode" (str):   categorical variable

    Returns:
        tuple: (objective, features, constraints)
            objective (float): value to minimize.
            features (dict): 2 feature descriptors used for MAP-Elites binning.
            constraints (dict): 2 inequality constraints, feasible when <= 0.
    """
    # ------------------------------------------------------------------
    # 1) Read decision variables
    # ------------------------------------------------------------------
    x = float(genome["x"])      # continuous
    y = float(genome["y"])      # continuous
    n = int(genome["n"])        # discrete / integer (ordered)
    mode = str(genome["mode"])  # categorical

    # Map the categorical choice to a numeric contribution.
    # (Categorical variables have no natural order; we define this mapping ourselves.)
    mode_bias = {
        "low": -0.4,
        "mid": 0.0,
        "high": 0.6,
    }[mode]

    # ------------------------------------------------------------------
    # 2) Objective (to minimize)
    # ------------------------------------------------------------------
    # A simple synthetic objective mixing all variable types.
    objective = (
        (x - 0.8) ** 2
        + 0.6 * (y + 0.5) ** 2
        + 0.08 * (n - 3) ** 2
        + 0.15 * mode_bias ** 2
        - 0.25 * x * mode_bias
    )

    # ------------------------------------------------------------------
    # 3) Features (2 descriptors -> 2D QD map)
    # ------------------------------------------------------------------
    # Features describe the "type" / behavior of a solution.
    # They are used to place solutions in archive bins (diversity), not as objectives.
    features = {
        "f1": x + 0.35 * y + 0.15 * n + mode_bias,
        "f2": y - 0.20 * x + 0.08 * (n - 3) + 0.40 * abs(mode_bias),
    }

    # ------------------------------------------------------------------
    # 4) Constraints (2 inequalities, feasible when <= 0)
    # ------------------------------------------------------------------
    # g1: simple linear limit involving continuous and discrete variables.
    g1 = x + y + 0.15 * n - 3.2

    # g2: nonlinear limit involving continuous, discrete, and categorical variables.
    mode_penalty = {"low": 0.0, "mid": 0.3, "high": 0.6}[mode]
    g2 = (x - 1.2) ** 2 + 0.8 * (y + 0.3) ** 2 + 0.10 * n + mode_penalty - 2.5

    constraints = {
        "g1": g1,
        "g2": g2,
    }

    # Return order is important: (objective, features, constraints)
    return objective, features, constraints


def build_optimizer(*, initial_archive=None, initial_archive_mode="copy", checkpoint_path=None):
    """Create a MAP-Elites instance for this example.

    Putting the configuration in a small helper keeps the main script readable and
    makes it easy to run the same problem with different initialization settings.
    """
    return MAPElites(
        # Problem definition
        space=[
            Continuous("x", -2.0, 2.0),                  # continuous variable
            Continuous("y", -2.0, 2.0),                  # continuous variable
            Integer("n", 1, 5),                          # discrete ordered variable
            Categorical("mode", ["low", "mid", "high"]), # categorical variable
        ],
        evaluate=evaluate,
        # 2D feature map bounds (must match feature keys returned by evaluate()).
        feature_bounds={
            "f1": (-3.0, 4.0),
            "f2": (-3.0, 3.0),
        },
        # Number of bins per feature axis (20 x 20 archive).
        feature_bins={
            "f1": 20,
            "f2": 20,
        },
        # Initial random/LHS design of experiments (used only when initial_archive is None).
        initial_DoE_size=80,
        # Number of offspring generated per generation.
        population_size=80,
        # Number of MAP-Elites generations.
        n_generations=200,
        # Mutation probability per variable.
        mutation_rate=0.25,  # 1/4 variables on average
        # Continuous mutation scale (fraction of variable range).
        sigma=0.1,
        # Mutation mode for ordered integer variables ("distance" or "uniform").
        discrete_mutation="distance",
        # Feasibility rule: constraint is satisfied when g(x) <= tolerance.
        constraint_tolerance=0.0,
        # Minimize the objective.
        minimize=True,
        # Seed for reproducibility.
        seed=0,
        # Save QD-map snapshots during the run (post-treatment / hot start).
        snapshot_every=20,
        # Periodic checkpoint saved to disk (useful for long runs).
        # Enabled only when a checkpoint path is provided.
        checkpoint_every=20 if checkpoint_path is not None else None,
        checkpoint_path=checkpoint_path,
        checkpoint_on_final=checkpoint_path is not None,
        # Hot-start options:
        # - initial_archive=None            -> default LHS initialization
        # - initial_archive="snapshot.json" -> initialize from a saved QD map
        # - initial_archive_mode="copy"     -> import elites without re-evaluation
        # - initial_archive_mode="reevaluate" -> re-evaluate imported genomes
        initial_archive=initial_archive,
        initial_archive_mode=initial_archive_mode,
    )


def print_result_summary(title: str, result) -> None:
    """Print a compact summary of a MAP-Elites result."""
    print(f"\n=== {title} ===")
    print(f"Evaluations      : {result.evaluations}")
    print(f"Archive size     : {result.archive.size} / {result.archive.capacity}")
    print(f"Coverage         : {result.coverage:.2%}")
    print(f"QD score         : {result.qd_score:.4f}")

    best = result.best()
    if best is None:
        print("No feasible elite found.")
        return

    print("Best feasible elite:")
    print(f"  objective   : {best.objective:.6f}")
    print(f"  genome      : {best.genome}")
    print(f"  features    : {best.features}")
    print(f"  constraints : {best.constraints}")


def main() -> None:
    """Run the example: normal run, save snapshot, then hot-start from snapshot."""
    out_dir = os.path.dirname(__file__)
    checkpoint_path = os.path.join(out_dir, "qd_checkpoint.json")

    # ------------------------------------------------------------------
    # 1) Normal run (default LHS initialization)
    # ------------------------------------------------------------------
    me = build_optimizer(checkpoint_path=checkpoint_path)
    result = me.run()
    print_result_summary("Run 1: default LHS initialization", result)

    # The periodic checkpoint file is useful if a long run is interrupted.
    # Here we reload it to show that the QD map was saved to disk.
    checkpoint = ArchiveSnapshot.load_json(checkpoint_path)
    print(f"\nPeriodic checkpoint loaded from: {checkpoint_path}")
    print(
        f"  checkpoint generation={checkpoint.generation}, "
        f"evaluations={checkpoint.evaluations}, "
        f"elites={checkpoint.archive_size}"
    )

    # Show a few elites to illustrate diversity.
    elites = sorted(result.archive.elites(), key=lambda e: (e.features["f1"], e.features["f2"]))
    print("\nSample of diverse feasible elites (run 1):")
    for elite in elites[:: max(1, len(elites) // 8)][:8]:
        g = elite.genome
        print(
            "  "
            f"obj={elite.objective: .4f} | "
            f"f1={elite.features['f1']:+.3f} f2={elite.features['f2']:+.3f} | "
            f"x={g['x']:+.2f} y={g['y']:+.2f} n={g['n']} mode={g['mode']:<4} | "
            f"g1={elite.constraints['g1']:+.3f} g2={elite.constraints['g2']:+.3f}"
        )

    # ------------------------------------------------------------------
    # 2) Save one QD-map snapshot to JSON (for hot start / post-treatment)
    # ------------------------------------------------------------------
    # We pick an intermediate snapshot to show that a saved QD map can be reused.
    snapshot_iter = 40
    snapshot_path = os.path.join(out_dir, "qd_map_snapshot_iter_40.json")
    result.get_snapshot(snapshot_iter).save_json(snapshot_path)
    print(f"\nSaved QD-map snapshot (iteration {snapshot_iter}) to: {snapshot_path}")

    # ------------------------------------------------------------------
    # 3) Hot-start run from a saved QD map
    # ------------------------------------------------------------------
    # You can hot-start from any saved snapshot JSON.
    # Here we use the periodic checkpoint file (the same mechanism protects long runs
    # if the process is killed: the last checkpoint remains on disk).
    # mode="copy" imports the saved elites directly (no re-evaluation).
    # mode="reevaluate" would re-run evaluate() on imported genomes.
    me_hot = build_optimizer(initial_archive=checkpoint_path, initial_archive_mode="copy")
    result_hot = me_hot.run()
    print_result_summary("Run 2: hot start from periodic checkpoint (copy mode)", result_hot)

    # ------------------------------------------------------------------
    # 4) Save plots (optional, requires matplotlib)
    # ------------------------------------------------------------------
    # (We also show cmap usage again here; cmap can be any matplotlib colormap name/object.)
    # You can also plot directly from a saved checkpoint JSON file:
    # ArchiveSnapshot.plot_json(checkpoint_path, cmap="viridis", save_path="qd_checkpoint.pdf")
    map_path = os.path.join(out_dir, "qd_map.pdf")
    conv_path = os.path.join(out_dir, "qd_convergence.pdf")
    snap_map_path = os.path.join(out_dir, "qd_map_iter_40.pdf")
    checkpoint_map_path = os.path.join(out_dir, "qd_map_checkpoint.pdf")

    try:
        # Colormap used for QD maps (matplotlib colormap name or object).
        qd_cmap = "viridis"

        result.plot(
            save_path=map_path,
            annotate_best=True,
            cmap=qd_cmap,  # user can change this colormap
            # log_scale=True,  # optional: log colormap (requires strictly positive objectives)
            title="QD map (2 features, mixed variables, 2 constraints)",
        )
        result.plot_convergence(
            save_path=conv_path,
            show_best_objective=True,
            title="MAP-Elites convergence",
        )
        # Plot the intermediate QD map snapshot saved during the run.
        result.plot_map(
            snapshot_iter,
            save_path=snap_map_path,
            annotate_best=True,
            cmap=qd_cmap,
            title=f"QD map snapshot at iteration {snapshot_iter}",
        )
        # Plot directly from a saved checkpoint JSON file (same as snapshot plotting).
        ArchiveSnapshot.plot_json(
            checkpoint_path,
            save_path=checkpoint_map_path,
            annotate_best=True,
            cmap=qd_cmap,
            # log_scale=True,  # optional: log colormap (requires strictly positive objectives)
            title="QD map loaded from periodic checkpoint file",
        )
        print(
            f"\nSaved plots:\n  - {map_path}\n  - {conv_path}\n  - {snap_map_path}\n  - {checkpoint_map_path}"
        )
    except ImportError as err:
        print(f"\nPlot not generated ({err}). Install matplotlib to enable plotting.")


if __name__ == "__main__":
    main()
