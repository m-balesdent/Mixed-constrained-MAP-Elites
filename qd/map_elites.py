"""MAP-Elites solver for mixed variables and constraints.

This module implements a practical MAP-Elites loop inspired by Algorithm 2 from:
Brevault & Balesdent (2024), "Bayesian Quality-Diversity approaches for
constrained optimization problems with mixed continuous, discrete and
categorical variables".

What this implementation does
-----------------------------
- Supports mixed decision variables:
  - continuous (real-valued)
  - integer/discrete ordered
  - categorical (unordered)
- Supports inequality constraints using the convention:
    feasible if g_i(x) <= constraint_tolerance
- Uses a single user-provided evaluation function that returns:
    (objective, features, constraints)
  This is convenient when the real black-box evaluation is expensive.
- Stores elites in a discretized feature archive (QD map).
- Optionally stores archive snapshots during the run for post-treatment.

What this implementation does NOT do
------------------------------------
- It does not implement the full Bayesian QD / surrogate-model loop (Algorithm 1).
- It does not perform multi-objective optimization.

The code is written to be easy to read and modify for teaching purposes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .archive import Archive, ArchiveSnapshot, Elite
from .space import Categorical, Continuous, Dimension, Integer, SearchSpace
from .viz import plot_archive


# Type aliases used for readability.
# Evaluation returned by the user function: (objective, features, constraints)
Evaluation = Tuple[float, Mapping[str, Any], Mapping[str, float]]
EvaluateFn = Callable[[Dict[str, Any]], Evaluation]


@dataclass
class GenerationStats:
    """Statistics recorded after an iteration/generation.

    Attributes:
        generation: Generation number.
            - 0 corresponds to the state after the initial DoE/population.
            - 1..N correspond to MAP-Elites loop iterations.
        evaluations: Total number of objective/feature evaluations performed so far.
        archive_size: Number of filled archive bins.
        coverage: Fraction of bins filled (archive_size / archive_capacity).
        qd_score: QD score of the current archive (stable score with offset=0).
        best_objective: Best feasible objective in the archive (or None if empty).
    """

    generation: int
    evaluations: int
    archive_size: int
    coverage: float
    qd_score: float
    best_objective: Optional[float]


@dataclass
class MAPElitesResult:
    """Container returned by :meth:`MAPElites.run`.

    It stores the final archive, the history of stats, and optional snapshots
    of the archive captured during the run.
    """

    archive: Archive
    history: List[GenerationStats] = field(default_factory=list)
    evaluations: int = 0
    snapshots: Dict[int, ArchiveSnapshot] = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        """Final archive coverage (fraction of filled bins)."""
        return self.archive.coverage

    @property
    def qd_score(self) -> float:
        """Final QD score using the stable convention (offset=0).

        For minimization this is ``sum(-objective)`` over filled cells.
        For maximization this is ``sum(objective)`` over filled cells.
        """
        return self.archive.qd_score(offset=0.0)

    def best(self) -> Optional[Elite]:
        """Return the best elite in the final archive."""
        return self.archive.best()

    def as_dataframe(self):
        """Return archive content as a pandas DataFrame if available.

        If pandas is not installed, returns a plain list of dictionaries.
        This keeps the package lightweight for students.
        """
        records = self.archive.as_records()
        try:
            import pandas as pd  # type: ignore

            return pd.DataFrame.from_records(records)
        except Exception:
            return records

    def plot(
        self,
        features: Optional[Sequence[str]] = None,
        *,
        ax: Any = None,
        cmap: Any = "viridis",
        show: bool = False,
        save_path: Optional[str] = None,
        title: Optional[str] = None,
        **kwargs: Any,
    ):
        """Plot the final archive (1D or 2D feature space).

        Args:
            features: One or two feature names to plot. Required if archive has >2 features.
            ax: Existing matplotlib axes (optional).
            cmap: Matplotlib colormap name or colormap object (2D map).
            show: If True, call ``plt.show()``.
            save_path: If provided, save the figure to this path (e.g. a PDF).
            title: Custom plot title.
            **kwargs: Forwarded to :func:`qd.viz.plot_archive`.
        """
        return plot_archive(
            self.archive,
            features=features,
            ax=ax,
            cmap=cmap,
            show=show,
            save_path=save_path,
            title=title,
            **kwargs,
        )

    def plot_convergence(
        self,
        *,
        ax: Any = None,
        show: bool = False,
        save_path: Optional[str] = None,
        title: Optional[str] = None,
        x_axis: str = "generation",
        show_best_objective: bool = False,
    ):
        """Plot convergence curves (QD score and coverage over time).

        Args:
            ax: Optional matplotlib axes to draw on.
            show: Whether to display the plot.
            save_path: Optional output path for the figure.
            title: Plot title.
            x_axis: "generation" or "evaluations".
            show_best_objective: Also plot best objective on a separate subplot.
        """
        # Import locally so plotting dependencies stay optional at import time.
        from .viz import plot_convergence

        return plot_convergence(
            self,
            ax=ax,
            show=show,
            save_path=save_path,
            title=title,
            x_axis=x_axis,
            show_best_objective=show_best_objective,
        )

    def snapshot_iterations(self) -> List[int]:
        """Return the sorted list of iteration numbers where snapshots were saved."""
        return sorted(self.snapshots.keys())

    def get_snapshot(self, iteration: int) -> ArchiveSnapshot:
        """Return one stored snapshot by iteration number.

        Raises:
            KeyError: if no snapshot exists for the requested iteration.
        """
        it = int(iteration)
        if it not in self.snapshots:
            available = self.snapshot_iterations()
            raise KeyError(
                f"No snapshot for iteration {it}. Available iterations: {available}"
            )
        return self.snapshots[it]

    def get_archive(self, iteration: int) -> Archive:
        """Reconstruct an :class:`Archive` from a stored snapshot.

        This is useful for post-treatment (custom plots, statistics, export).
        """
        return self.get_snapshot(iteration).to_archive()

    def plot_map(
        self,
        iteration: int,
        features: Optional[Sequence[str]] = None,
        *,
        ax: Any = None,
        cmap: Any = "viridis",
        norm: Any = None,
        log_scale: bool = False,
        show: bool = False,
        save_path: Optional[str] = None,
        title: Optional[str] = None,
        **kwargs: Any,
    ):
        """Plot the QD map for a stored snapshot iteration.

        Args:
            iteration: Snapshot generation/iteration number.
            features: One or two feature names to plot.
            cmap: Matplotlib colormap name or colormap object.
            norm: Optional matplotlib normalization object for the colormap.
            log_scale: If True, use logarithmic colormap normalization (2D map).
            save_path: Optional output path.

        Example:
            ``result.plot_map(100, save_path="qd_map_100.pdf", cmap="viridis", log_scale=True)``
        """
        # Rebuild an archive from the snapshot, then reuse the normal plotting function.
        archive = self.get_archive(iteration)

        # Provide a default informative title if the user did not set one.
        if title is None:
            title = (
                f"QD map at iteration {int(iteration)} | "
                f"coverage={archive.coverage:.2%} | filled={archive.size}/{archive.capacity}"
            )

        return plot_archive(
            archive,
            features=features,
            ax=ax,
            cmap=cmap,
            norm=norm,
            log_scale=log_scale,
            show=show,
            save_path=save_path,
            title=title,
            **kwargs,
        )

    @staticmethod
    def plot_checkpoint(
        path: str | Path,
        features: Optional[Sequence[str]] = None,
        *,
        ax: Any = None,
        cmap: Any = "viridis",
        norm: Any = None,
        log_scale: bool = False,
        show: bool = False,
        save_path: Optional[str] = None,
        title: Optional[str] = None,
        **kwargs: Any,
    ):
        """Plot a QD map directly from a saved checkpoint/snapshot JSON file.

        File-based equivalent of ``plot_map()`` (which uses in-memory snapshots).
        """
        snap = ArchiveSnapshot.load_json(path)
        archive = snap.to_archive()
        if title is None:
            title = (
                f"QD map at iteration {int(snap.generation)} | "
                f"coverage={archive.coverage:.2%} | filled={archive.size}/{archive.capacity}"
            )
        return plot_archive(
            archive,
            features=features,
            ax=ax,
            cmap=cmap,
            norm=norm,
            log_scale=log_scale,
            show=show,
            save_path=save_path,
            title=title,
            **kwargs,
        )


class MAPElites:
    """Mixed-variable, constrained MAP-Elites optimizer.

    This class implements the MAP-Elites loop (Algorithm 2 style) with:
    - mixed search spaces (continuous / integer / categorical),
    - feasibility-first archive insertion for constrained problems,
    - optional periodic snapshots for post-treatment.

    Parameters
    ----------
    space:
        Search space definition. Either a :class:`SearchSpace` instance or a list
        of dimension objects (:class:`Continuous`, :class:`Integer`, :class:`Categorical`).
    evaluate:
        User function taking a genome dict and returning:
        ``(objective, features_dict, constraints_dict)``.
        - objective: scalar float (minimized by default)
        - features_dict: dict mapping feature name -> numeric value
        - constraints_dict: dict mapping constraint name -> g(x) value
          (feasible when <= constraint_tolerance)
    feature_bounds:
        Mapping ``feature_name -> (min, max)`` defining the archive bounds.
    feature_bins:
        Mapping ``feature_name -> bins_spec`` where ``bins_spec`` is either:
        - an int (number of uniform bins), or
        - an explicit list/array of bin edges.
    initial_DoE_size:
        Number of initial random/LHS samples evaluated before the main loop.
        (In the paper notation this is similar to N.)
    population_size:
        Number of offspring generated per generation (batch size in the loop).
    n_generations:
        Number of MAP-Elites generations to run.
    mutation_rate:
        Probability of mutating each variable. If None, uses ``1 / n_dimensions``.
    sigma:
        Gaussian mutation scale for continuous variables, expressed as a fraction
        of each variable range.
    discrete_mutation:
        Mutation mode for integer/ordered discrete variables:
        - ``"distance"``: nearby levels are more likely
        - ``"uniform"``: any other admissible level is equally likely
        Categorical variables always use uniform mutation over other categories.
    constraint_tolerance:
        Feasibility threshold for constraints (g <= tolerance is feasible).
    minimize:
        If True, lower objective is better. If False, higher is better.
    seed:
        Random seed for reproducibility.
    max_evaluations:
        Optional hard cap on total number of evaluations.
    snapshot_every:
        If set, save a snapshot every N generations (and generation 0).
    snapshot_iterations:
        Optional explicit set/list of generation numbers to snapshot.
    snapshot_on_final:
        If snapshots are enabled, also save the final generation if missing.
    initial_archive:
        Optional pre-saved QD map/archive used to initialize the run (hot start).
        Accepted inputs are: Archive, ArchiveSnapshot, snapshot dict, or a path to a
        JSON snapshot file. If None (default), initialization uses LHS DoE sampling.
    initial_archive_mode:
        How to use ``initial_archive``:
        - ``"copy"`` (default): copy stored elites into the archive (no re-evaluation)
        - ``"reevaluate"``: re-evaluate stored genomes with the current evaluate() function
    checkpoint_every:
        Optional period (in generations) for saving the current QD map/archive to disk.
        Useful for long runs: if the process is killed, the last checkpoint file remains.
        Requires ``checkpoint_path``.
    checkpoint_path:
        Output path for checkpoint files (JSON snapshot format). Can contain placeholders
        ``{generation}`` and ``{evaluations}`` (e.g. ``"checkpoints/qd_{generation:05d}.json"``).
        If no placeholder is used, the same file is overwritten at each checkpoint.
    checkpoint_on_final:
        When checkpointing is enabled, also save a final checkpoint at the end of the run.
    """

    def __init__(
        self,
        space: Sequence[Dimension] | SearchSpace,
        evaluate: EvaluateFn,
        feature_bounds: Mapping[str, Tuple[float, float]],
        feature_bins: Mapping[str, Any],
        *,
        initial_DoE_size: int = 100,
        population_size: Optional[int] = None,
        n_generations: int = 200,
        mutation_rate: Optional[float] = None,
        sigma: float = 0.1,
        discrete_mutation: str = "distance",
        constraint_tolerance: float = 0.0,
        minimize: bool = True,
        seed: Optional[int] = None,
        max_evaluations: Optional[int] = None,
        snapshot_every: Optional[int] = None,
        snapshot_iterations: Optional[Sequence[int]] = None,
        snapshot_on_final: bool = True,
        initial_archive: Any = None,
        initial_archive_mode: str = "copy",
        checkpoint_every: Optional[int] = None,
        checkpoint_path: str | Path | None = None,
        checkpoint_on_final: bool = True,
    ) -> None:
        # Accept either a SearchSpace or a raw list of dimensions.
        self.space = space if isinstance(space, SearchSpace) else SearchSpace(space)
        self.evaluate_fn = evaluate

        # Main algorithm hyperparameters.
        self.initial_DoE_size = int(initial_DoE_size)
        # By default, use the same size for the generation batch as the initial DoE.
        self.population_size = int(population_size) if population_size is not None else int(self.initial_DoE_size)
        self.n_generations = int(n_generations)
        self.sigma = float(sigma)
        self.discrete_mutation = str(discrete_mutation)

        # Validate the discrete mutation mode early (clear error for students/users).
        allowed_discrete_mutations = {"distance", "uniform"}
        if self.discrete_mutation not in allowed_discrete_mutations:
            raise ValueError(
                f"discrete_mutation must be one of {sorted(allowed_discrete_mutations)}, "
                f"got {self.discrete_mutation!r}"
            )

        self.constraint_tolerance = float(constraint_tolerance)
        self.minimize = bool(minimize)
        self.max_evaluations = int(max_evaluations) if max_evaluations is not None else None

        # Dedicated RNG for reproducibility.
        self.rng = np.random.default_rng(seed)

        # Snapshot configuration.
        self.snapshot_every = None if snapshot_every is None else int(snapshot_every)
        self.snapshot_iterations = (
            None
            if snapshot_iterations is None
            else {int(i) for i in snapshot_iterations}
        )
        self.snapshot_on_final = bool(snapshot_on_final)

        # Optional hot-start initialization from a pre-saved QD map/archive.
        self.initial_archive = initial_archive
        self.initial_archive_mode = str(initial_archive_mode)
        allowed_init_modes = {"copy", "reevaluate"}
        if self.initial_archive_mode not in allowed_init_modes:
            raise ValueError(
                f"initial_archive_mode must be one of {sorted(allowed_init_modes)}, "
                f"got {self.initial_archive_mode!r}"
            )

        # Optional periodic checkpointing to disk (QD-map snapshots saved as JSON files).
        self.checkpoint_every = None if checkpoint_every is None else int(checkpoint_every)
        self.checkpoint_path = None if checkpoint_path is None else str(checkpoint_path)
        self.checkpoint_on_final = bool(checkpoint_on_final)

        # --- Basic input validation ---
        if self.initial_DoE_size <= 0:
            raise ValueError("initial_DoE_size must be > 0")
        if self.population_size <= 0:
            raise ValueError("population_size must be > 0")
        if self.n_generations < 0:
            raise ValueError("n_generations must be >= 0")
        if self.snapshot_every is not None and self.snapshot_every <= 0:
            raise ValueError("snapshot_every must be > 0")
        if self.snapshot_iterations is not None and any(i < 0 for i in self.snapshot_iterations):
            raise ValueError("snapshot_iterations values must be >= 0")
        if self.checkpoint_every is not None and self.checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be > 0")
        if self.checkpoint_every is not None and not self.checkpoint_path:
            raise ValueError("checkpoint_path must be provided when checkpoint_every is set")
        if self.checkpoint_path is not None and self.checkpoint_every is None and not self.checkpoint_on_final:
            raise ValueError("checkpoint_path was provided but no checkpointing is enabled")

        # Default mutation rate: mutate one variable on average.
        self.mutation_rate = (
            float(mutation_rate)
            if mutation_rate is not None
            else 1.0 / max(1, len(self.space.dimensions))
        )
        if not (0.0 < self.mutation_rate <= 1.0):
            raise ValueError("mutation_rate must be in (0, 1]")

        # Create the archive (feature-space discretization + elite storage).
        # We use the key order of feature_bounds to define the feature order.
        feature_names = list(feature_bounds.keys())
        self.archive = Archive(
            feature_names=feature_names,
            feature_bounds=feature_bounds,
            feature_bins=feature_bins,
            minimize=self.minimize,
            constraint_tolerance=self.constraint_tolerance,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, n_generations: Optional[int] = None) -> MAPElitesResult:
        """Run MAP-Elites and return the result object.

        Args:
            n_generations: Optional override for the number of generations.
                If omitted, uses ``self.n_generations``.

        Returns:
            :class:`MAPElitesResult` containing the final archive, stats history,
            and any saved snapshots.
        """
        gens = self.n_generations if n_generations is None else int(n_generations)

        # Result container (history and snapshots are filled during the run).
        result = MAPElitesResult(archive=self.archive, history=[], evaluations=0, snapshots={})

        # ------------------------------------------------------------------
        # Initialization (generation 0)
        # Either:
        # - default LHS DoE initialization, or
        # - hot start from a pre-saved QD map/archive.
        # ------------------------------------------------------------------
        if self.initial_archive is None:
            # Algorithm 2 (paper) mapping:
            #   1) Initial population X (DoE), often LHS
            #   2) Evaluate objective/features/constraints
            #   3) Update archive A with feasible/better solutions
            init_pop = self.space.latin_hypercube_sample(self.initial_DoE_size, self.rng)
            self._evaluate_and_add_population(init_pop, result)
        else:
            self._initialize_from_archive(self.initial_archive, result)

        # Record generation 0 = state after initialization.
        result.history.append(self._stats(0, result))
        self._maybe_save_snapshot(result, generation=0, total_generations=gens)
        self._maybe_checkpoint(result, generation=0, total_generations=gens)

        # ------------------------------------------------------------------
        # Main MAP-Elites loop (repeat for n generations)
        # ------------------------------------------------------------------
        for gen in range(1, gens + 1):
            # Stop early if an evaluation budget was set and reached.
            if self._budget_reached(result):
                break

            # Step 5 (selection): randomly select parents from current elites.
            parents = self._select_parents(self.population_size)

            # Step 6 (variation): mutate selected parents to create offspring.
            children = [self._mutate(parent) for parent in parents]

            # Steps 7-8 (evaluation + archive update).
            self._evaluate_and_add_population(children, result)

            # Record stats and optional snapshot for this generation.
            result.history.append(self._stats(gen, result))
            self._maybe_save_snapshot(result, generation=gen, total_generations=gens)
            self._maybe_checkpoint(result, generation=gen, total_generations=gens)

        # Safety fallback: make sure history is never empty.
        if not result.history:
            result.history.append(self._stats(0, result))
            self._maybe_save_snapshot(result, generation=0, total_generations=gens)
            self._maybe_checkpoint(result, generation=0, total_generations=gens)

        # If snapshots are enabled, ensure the final generation is available.
        if self._snapshots_enabled() and self.snapshot_on_final and result.history:
            final_gen = int(result.history[-1].generation)
            if final_gen not in result.snapshots:
                self._save_snapshot(result, final_gen)

        # Save a final checkpoint on normal completion (useful with fixed file names).
        if self._checkpoints_enabled() and self.checkpoint_on_final and result.history:
            final_gen = int(result.history[-1].generation)
            # Avoid duplicate write when the final generation was already checkpointed.
            if not (self.checkpoint_every is not None and (final_gen == 0 or final_gen % self.checkpoint_every == 0)):
                self._save_checkpoint(result, final_gen)

        return result

    # ------------------------------------------------------------------
    # Internal helpers (not part of the public API)
    # ------------------------------------------------------------------
    def _snapshots_enabled(self) -> bool:
        """Return True if any snapshot option is active."""
        return self.snapshot_every is not None or self.snapshot_iterations is not None

    def _should_snapshot(self, generation: int, total_generations: int) -> bool:
        """Decide whether a snapshot should be saved at this generation."""
        if not self._snapshots_enabled():
            return False

        gen = int(generation)

        # Explicit list has priority/additive effect.
        if self.snapshot_iterations is not None and gen in self.snapshot_iterations:
            return True

        if self.snapshot_every is not None:
            # Always save generation 0 when periodic snapshots are enabled.
            if gen == 0:
                return True
            # Save periodic generations.
            if gen % self.snapshot_every == 0:
                return True
            # Optionally save the last generation even if not on the period.
            if self.snapshot_on_final and gen == int(total_generations):
                return True

        return False

    def _save_snapshot(self, result: MAPElitesResult, generation: int) -> None:
        """Capture and store a snapshot of the current archive."""
        result.snapshots[int(generation)] = ArchiveSnapshot.from_archive(
            self.archive,
            generation=int(generation),
            evaluations=int(result.evaluations),
            qd_score=float(self.archive.qd_score(offset=0.0)),
        )

    def _maybe_save_snapshot(self, result: MAPElitesResult, generation: int, total_generations: int) -> None:
        """Save a snapshot only when configured to do so."""
        if self._should_snapshot(generation, total_generations):
            self._save_snapshot(result, generation)

    def _checkpoints_enabled(self) -> bool:
        """Return True if periodic/final checkpoint saving to disk is enabled."""
        return self.checkpoint_path is not None and (self.checkpoint_every is not None or self.checkpoint_on_final)

    def _checkpoint_file_path(self, generation: int, evaluations: int) -> Path:
        """Build the checkpoint file path for a given generation."""
        assert self.checkpoint_path is not None
        path_str = str(self.checkpoint_path)
        # Allow template paths like ".../qd_{generation:05d}.json".
        try:
            path_str = path_str.format(generation=int(generation), evaluations=int(evaluations))
        except Exception:
            # Keep the raw path if formatting fails (e.g. user used unrelated braces).
            path_str = str(self.checkpoint_path)
        p = Path(path_str)
        if p.suffix.lower() != ".json":
            # Keep it simple and explicit: snapshots are JSON.
            p = p.with_suffix(".json")
        return p

    def _save_checkpoint(self, result: MAPElitesResult, generation: int) -> str:
        """Write the current QD map/archive to a JSON checkpoint file."""
        snap = ArchiveSnapshot.from_archive(
            self.archive,
            generation=int(generation),
            evaluations=int(result.evaluations),
            qd_score=float(self.archive.qd_score(offset=0.0)),
        )
        path = self._checkpoint_file_path(generation=generation, evaluations=result.evaluations)
        return snap.save_json(path)

    def _maybe_checkpoint(self, result: MAPElitesResult, generation: int, total_generations: int) -> None:
        """Periodically save a checkpoint file so progress is not lost on interruption."""
        if not self._checkpoints_enabled():
            return
        gen = int(generation)
        should = False
        if self.checkpoint_every is not None:
            if gen == 0 or (gen % self.checkpoint_every == 0):
                should = True
            elif self.checkpoint_on_final and gen == int(total_generations):
                should = True
        if should:
            self._save_checkpoint(result, gen)

    def _budget_reached(self, result: MAPElitesResult) -> bool:
        """Check the evaluation budget stopping condition."""
        return self.max_evaluations is not None and result.evaluations >= self.max_evaluations

    def _evaluate_one(self, genome: Dict[str, Any]) -> Evaluation:
        """Validate one genome, evaluate it, and normalize the output format.

        Returns:
            (objective, features, constraints)
        """
        # Safety: ensure genome is valid and inside bounds before calling user code.
        genome = self.space.clip(self.space.validate(genome))

        # Call the user-provided black-box evaluator.
        out = self.evaluate_fn(dict(genome))

        # Validate output structure for clearer debugging.
        if not (isinstance(out, tuple) and len(out) == 3):
            raise ValueError(
                "evaluate function must return a tuple: (objective, features, constraints)"
            )

        objective, features, constraints = out

        # Allow users to return None for constraints.
        if constraints is None:
            constraints = {}

        # Convert to standard Python types/dicts.
        return float(objective), dict(features), dict(constraints)

    def _evaluate_and_add_population(self, population: Sequence[Dict[str, Any]], result: MAPElitesResult) -> None:
        """Evaluate a batch of genomes and attempt to insert each one into the archive."""
        for genome in population:
            # Respect the global evaluation budget if configured.
            if self._budget_reached(result):
                break

            # Evaluate candidate.
            objective, features, constraints = self._evaluate_one(genome)
            result.evaluations += 1

            # Try to insert into the archive (archive handles feasibility/replacement rules).
            self.archive.add(
                genome=genome,
                objective=objective,
                features=features,
                constraints=constraints,
            )

    def _select_parents(self, n: int) -> List[Dict[str, Any]]:
        """Select parent genomes from the archive (Algorithm 2, step 5).

        If the archive is still empty (e.g. no feasible solution yet), we sample
        fresh random genomes to keep the search moving.
        """
        elites = self.archive.sample_elites(self.rng, n)
        if elites:
            # Return copies so mutations never modify stored elites.
            return [dict(e.genome) for e in elites]

        # Fallback when no elite exists yet.
        return self.space.latin_hypercube_sample(n, self.rng)

    def _mutate(self, genome: Dict[str, Any]) -> Dict[str, Any]:
        """Mutate a genome to create one offspring (Algorithm 2, step 6).

        Each variable is mutated independently with probability ``mutation_rate``.
        If no variable is mutated (possible when mutation_rate is small), we force
        exactly one variable to mutate to avoid a no-op offspring.
        """
        # Work on a copy (never mutate the parent in place).
        child = dict(genome)

        # First pass: probabilistic per-variable mutation.
        for dim in self.space.dimensions:
            if float(self.rng.random()) > self.mutation_rate:
                continue

            name = dim.name
            value = child[name]

            # Dispatch mutation rule according to variable type.
            if isinstance(dim, Continuous):
                child[name] = dim.mutate(float(value), self.rng, sigma=self.sigma)
            elif isinstance(dim, Integer):
                child[name] = dim.mutate(int(value), self.rng, mode=self.discrete_mutation)
            elif isinstance(dim, Categorical):
                child[name] = dim.mutate(value, self.rng)
            else:
                raise TypeError(f"Unsupported dimension type: {type(dim)!r}")

        # Second pass (fallback): guarantee at least one change.
        if child == genome:
            dim = self.space.dimensions[int(self.rng.integers(0, len(self.space.dimensions)))]
            name = dim.name
            value = child[name]

            if isinstance(dim, Continuous):
                child[name] = dim.mutate(float(value), self.rng, sigma=self.sigma)
            elif isinstance(dim, Integer):
                child[name] = dim.mutate(int(value), self.rng, mode=self.discrete_mutation)
            elif isinstance(dim, Categorical):
                child[name] = dim.mutate(value, self.rng)

        # Final clipping/validation safeguard.
        return self.space.clip(child)

    def _stats(self, generation: int, result: MAPElitesResult) -> GenerationStats:
        """Build a :class:`GenerationStats` snapshot for the current archive state."""
        best = self.archive.best()
        return GenerationStats(
            generation=generation,
            evaluations=result.evaluations,
            archive_size=self.archive.size,
            coverage=self.archive.coverage,
            qd_score=result.qd_score,
            best_objective=None if best is None else float(best.objective),
        )

    # ------------------------------------------------------------------
    # Hot-start initialization helpers
    # ------------------------------------------------------------------
    def _initialize_from_archive(self, source: Any, result: MAPElitesResult) -> None:
        """Initialize generation 0 from a pre-saved QD map/archive.

        Supported sources:
        - Archive
        - ArchiveSnapshot
        - snapshot dict (ArchiveSnapshot.to_dict() format)
        - JSON file path (str/Path) containing a snapshot dict
        """
        source_archive = self._load_initial_archive_source(source)

        # Basic compatibility checks to catch common mismatches early.
        if list(source_archive.feature_names) != list(self.archive.feature_names):
            raise ValueError(
                "initial_archive feature_names do not match this MAPElites configuration: "
                f"{source_archive.feature_names} != {self.archive.feature_names}"
            )
        if tuple(int(n) for n in source_archive.n_bins_per_dim) != tuple(int(n) for n in self.archive.n_bins_per_dim):
            raise ValueError(
                "initial_archive binning does not match this MAPElites configuration: "
                f"{source_archive.n_bins_per_dim} != {self.archive.n_bins_per_dim}"
            )

        if self.initial_archive_mode == "copy":
            # Copy stored elites directly into the current archive (no re-evaluation).
            for elite in source_archive.elites():
                self.archive.add(
                    genome=elite.genome,
                    objective=elite.objective,
                    features=elite.features,
                    constraints=elite.constraints,
                )
            return

        # "reevaluate" mode: keep genomes but recompute objective/features/constraints
        # with the current evaluation function.
        genomes = [dict(elite.genome) for elite in source_archive.elites()]
        self._evaluate_and_add_population(genomes, result)

    def _load_initial_archive_source(self, source: Any) -> Archive:
        """Normalize supported initial-archive inputs to an Archive object."""
        if isinstance(source, Archive):
            return source.copy()
        if isinstance(source, ArchiveSnapshot):
            return source.to_archive()

        # Dict payload (e.g. JSON-loaded snapshot dict)
        if isinstance(source, Mapping):
            return ArchiveSnapshot.from_dict(source).to_archive()

        # JSON file path
        if isinstance(source, (str, Path)):
            p = Path(source)
            if p.exists() and p.is_file():
                # Try snapshot JSON first (recommended format).
                try:
                    return ArchiveSnapshot.load_json(p).to_archive()
                except Exception as e:
                    # Fallback: maybe the file contains a plain dict in compatible format.
                    try:
                        data = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        raise ValueError(
                            f"Could not load initial archive JSON file: {p}"
                        ) from e
                    if isinstance(data, Mapping):
                        return ArchiveSnapshot.from_dict(data).to_archive()
                    raise ValueError(
                        f"Unsupported JSON content in initial archive file {p}: expected object/dict"
                    ) from e
            raise ValueError(f"initial_archive path does not exist or is not a file: {p}")

        raise TypeError(
            "initial_archive must be an Archive, ArchiveSnapshot, snapshot dict, or path to a JSON file. "
            f"Got: {type(source)!r}"
        )
