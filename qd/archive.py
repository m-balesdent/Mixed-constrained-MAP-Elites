"""Archive structures for MAP-Elites.

The archive is the core data structure of MAP-Elites / Quality-Diversity:
- the feature space is discretized into bins (also called niches/cells),
- each bin stores at most one elite solution,
- a new solution enters a bin only if the bin is empty or the new solution is
  better (here: lower objective for minimization, by default).

This module also defines :class:`ArchiveSnapshot`, which stores a copy of the
archive at a given iteration. Snapshots are useful for post-treatment (e.g.
plotting how the QD map evolved over time).
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Elite:
    """A single elite solution stored in one archive bin.

    Attributes:
        genome: Decision variables (the candidate solution), as a dict
            mapping variable name -> value.
        objective: Scalar objective value returned by the evaluator.
        features: Feature/descriptor values used to place the solution in a bin.
            Example: {"f1": 0.2, "f2": -1.3}.
        constraints: Constraint values (convention: feasible when g <= tolerance).
            Example: {"g1": -0.1, "g2": 0.0}.
        bin_index: Integer index of the bin in the discretized feature grid.
            For a 2D feature space this looks like (i, j).
    """

    genome: Dict[str, Any]
    objective: float
    features: Dict[str, float]
    constraints: Dict[str, float]
    bin_index: Tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the elite to a plain Python dictionary.

        This is used when building serializable snapshots.
        We deepcopy the genome so later mutations do not accidentally modify the
        stored snapshot.
        """
        return {
            "genome": deepcopy(self.genome),
            "objective": float(self.objective),
            "features": dict(self.features),
            "constraints": dict(self.constraints),
            "bin_index": tuple(int(i) for i in self.bin_index),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Elite":
        """Rebuild an :class:`Elite` from dictionary data.

        This is the inverse of :meth:`to_dict`.
        """
        return cls(
            genome=deepcopy(dict(data["genome"])),
            objective=float(data["objective"]),
            features={str(k): float(v) for k, v in dict(data.get("features", {})).items()},
            constraints={str(k): float(v) for k, v in dict(data.get("constraints", {})).items()},
            bin_index=tuple(int(i) for i in data["bin_index"]),
        )


class Archive:
    """MAP-Elites archive over a discretized feature space.

    The archive stores one elite per occupied bin. A solution is eligible only if
    it is feasible (all constraints <= tolerance). Among feasible solutions in the
    same bin, we keep the best objective.

    Args:
        feature_names: Names of feature dimensions (order matters).
        feature_bounds: Mapping feature_name -> (min, max).
        feature_bins: Mapping feature_name -> either:
            - an integer number of bins, or
            - an explicit list/array of bin edges.
        minimize: If True, lower objective is better. If False, higher is better.
        constraint_tolerance: Feasibility tolerance for constraints g(x) <= tol.
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        feature_bounds: Mapping[str, Tuple[float, float]],
        feature_bins: Mapping[str, Any],
        *,
        minimize: bool = True,
        constraint_tolerance: float = 0.0,
    ) -> None:
        # Store configuration.
        self.feature_names = list(feature_names)
        if len(self.feature_names) == 0:
            raise ValueError("At least one feature is required")
        self.minimize = bool(minimize)
        self.constraint_tolerance = float(constraint_tolerance)

        # Bounds and bin edges are stored per feature.
        self.bounds: Dict[str, Tuple[float, float]] = {}
        self.edges: Dict[str, np.ndarray] = {}
        self.n_bins_per_dim: List[int] = []

        # Build/validate binning for each feature dimension.
        for name in self.feature_names:
            # --- Bounds ---
            if name not in feature_bounds:
                raise KeyError(f"Missing bounds for feature '{name}'")
            lo, hi = feature_bounds[name]
            lo, hi = float(lo), float(hi)
            if hi <= lo:
                raise ValueError(f"Feature '{name}' bounds must satisfy high > low")
            self.bounds[name] = (lo, hi)

            # --- Bin specification ---
            bins_spec = feature_bins[name] if name in feature_bins else None
            if bins_spec is None:
                raise KeyError(f"Missing bin specification for feature '{name}'")

            # Case 1: user gives an integer number of bins -> create uniform edges.
            if isinstance(bins_spec, int):
                if bins_spec <= 0:
                    raise ValueError(f"Number of bins for '{name}' must be > 0")
                edges = np.linspace(lo, hi, bins_spec + 1)
            else:
                # Case 2: user gives explicit bin edges.
                edges = np.asarray(list(bins_spec), dtype=float)
                if edges.ndim != 1 or len(edges) < 2:
                    raise ValueError(f"Bin edges for '{name}' must be a 1D sequence with >=2 values")
                if np.any(np.diff(edges) <= 0):
                    raise ValueError(f"Bin edges for '{name}' must be strictly increasing")
                # Note: edges may extend outside bounds; this is allowed by the code,
                # but users should usually provide edges consistent with bounds.

            # Store edges and number of bins for this feature.
            self.edges[name] = edges
            self.n_bins_per_dim.append(len(edges) - 1)

        # Internal storage: bin_index -> Elite.
        # A dict is convenient because most archives are sparse (many empty bins).
        self._cells: Dict[Tuple[int, ...], Elite] = {}

    @property
    def size(self) -> int:
        """Number of filled bins (number of elites currently in the archive)."""
        return len(self._cells)

    @property
    def capacity(self) -> int:
        """Total number of bins in the full grid (filled + empty)."""
        cap = 1
        for n in self.n_bins_per_dim:
            cap *= n
        return cap

    @property
    def coverage(self) -> float:
        """Fraction of bins filled: size / capacity."""
        return self.size / self.capacity if self.capacity > 0 else 0.0

    def _bin_index_1d(self, name: str, value: float) -> int:
        """Map one feature value to a 1D bin index.

        Values outside the edge range are clamped to the first/last bin.
        """
        edges = self.edges[name]
        n_bins = len(edges) - 1

        # np.digitize with internal edges returns:
        # 0 for < edges[1], ..., n_bins-1 for >= edges[-2]
        idx = int(np.digitize(float(value), edges[1:-1], right=False))

        # Clamp to valid range (robustness for out-of-range feature values).
        if idx < 0:
            idx = 0
        if idx >= n_bins:
            idx = n_bins - 1
        return idx

    def get_bin_index(self, features: Mapping[str, Any]) -> Tuple[int, ...]:
        """Compute the multidimensional bin index for a feature dictionary."""
        idx: List[int] = []
        for name in self.feature_names:
            # Every feature used by the archive must be present.
            if name not in features:
                raise KeyError(f"Missing feature '{name}'")
            idx.append(self._bin_index_1d(name, float(features[name])))

        # Return as tuple so it can be used as a dict key.
        return tuple(idx)

    def is_feasible(self, constraints: Mapping[str, float]) -> bool:
        """Check feasibility under inequality constraints g(x) <= tolerance."""
        tol = self.constraint_tolerance
        for v in constraints.values():
            # Any violated constraint makes the solution infeasible.
            if float(v) > tol:
                return False
        return True

    def _is_better(self, new_obj: float, old_obj: float) -> bool:
        """Compare two objective values according to minimize/maximize mode."""
        if self.minimize:
            return float(new_obj) < float(old_obj)
        return float(new_obj) > float(old_obj)

    def add(
        self,
        genome: Mapping[str, Any],
        objective: float,
        features: Mapping[str, Any],
        constraints: Optional[Mapping[str, float]] = None,
    ) -> Tuple[bool, Tuple[int, ...], str]:
        """Try to insert a solution into the archive.

        This implements the MAP-Elites archive update rule:
        - reject infeasible solutions,
        - if the target bin is empty: insert,
        - if the target bin is occupied: replace only if better.

        Args:
            genome: Candidate solution (decision variables).
            objective: Objective value.
            features: Feature values used for binning.
            constraints: Constraint values (g <= tol is feasible). Optional.

        Returns:
            (inserted, bin_index, reason)
            where reason is one of:
            - "inserted_empty"
            - "replaced_better"
            - "rejected_infeasible"
            - "rejected_not_better"
            - "rejected_invalid"
        """
        # Use an empty dict when no constraints are provided.
        constraints = dict(constraints or {})

        # Compute bin index and reject infeasible/invalid candidates.
        try:
            if not self.is_feasible(constraints):
                # Bin is still computed so the caller can inspect where it would have landed.
                bin_index = self.get_bin_index(features)
                return False, bin_index, "rejected_infeasible"
            bin_index = self.get_bin_index(features)
        except Exception:
            # Invalid features (missing key, non-numeric value, etc.).
            return False, tuple(), "rejected_invalid"

        # Normalize/clean data before storing.
        feat_dict = {name: float(features[name]) for name in self.feature_names}
        elite = Elite(
            genome=dict(genome),
            objective=float(objective),
            features=feat_dict,
            constraints={k: float(v) for k, v in constraints.items()},
            bin_index=bin_index,
        )

        # Lookup current occupant of the bin.
        current = self._cells.get(bin_index)

        # Empty bin -> insert directly.
        if current is None:
            self._cells[bin_index] = elite
            return True, bin_index, "inserted_empty"

        # Occupied bin -> replace only if the new solution is better.
        if self._is_better(elite.objective, current.objective):
            self._cells[bin_index] = elite
            return True, bin_index, "replaced_better"

        # Otherwise keep the existing elite.
        return False, bin_index, "rejected_not_better"

    def get(self, bin_index: Tuple[int, ...]) -> Optional[Elite]:
        """Return the elite stored at a bin index (or None if empty)."""
        return self._cells.get(tuple(bin_index))

    def elites(self) -> List[Elite]:
        """Return a list of all elites currently in the archive."""
        return list(self._cells.values())

    def items(self) -> List[Tuple[Tuple[int, ...], Elite]]:
        """Return (bin_index, elite) pairs."""
        return list(self._cells.items())

    def sample_elites(self, rng: np.random.Generator, n: int) -> List[Elite]:
        """Sample elites uniformly from the archive.

        This is used by MAP-Elites to select parents.
        - If n <= number of elites: sample without replacement.
        - If n > number of elites: sample with replacement.
        """
        elites = self.elites()
        if n <= 0 or not elites:
            return []

        if n <= len(elites):
            idx = rng.choice(len(elites), size=n, replace=False)
            return [elites[int(i)] for i in idx]

        # Not enough elites to sample without replacement.
        idx = rng.integers(0, len(elites), size=n)
        return [elites[int(i)] for i in idx]

    def best(self) -> Optional[Elite]:
        """Return the best elite in the whole archive (global best)."""
        elites = self.elites()
        if not elites:
            return None
        if self.minimize:
            return min(elites, key=lambda e: e.objective)
        return max(elites, key=lambda e: e.objective)

    def qd_score(self, offset: float = 0.0) -> float:
        """Compute a QD-score (sum of transformed objective values over filled bins).

        For minimization, raw objective values are transformed as (offset - objective),
        so lower objectives contribute more.

        Args:
            offset: Reference value used by the transform.
                - For minimization: choose offset >= max objective to keep contributions positive.
                - For maximization: choose offset <= min objective for a similar effect.

        Returns:
            The scalar QD-score.
        """
        if not self._cells:
            return 0.0

        # Gather objective values of all elites.
        vals = np.array([e.objective for e in self._cells.values()], dtype=float)

        if self.minimize:
            return float(np.sum(offset - vals))
        return float(np.sum(vals - offset))

    def as_records(self) -> List[Dict[str, Any]]:
        """Export archive content as a list of flat dictionaries.

        This format is convenient for pandas DataFrame conversion and CSV export.
        """
        records: List[Dict[str, Any]] = []
        for idx, elite in self._cells.items():
            row: Dict[str, Any] = {"bin": idx, "objective": elite.objective}

            # Flatten genome/features/constraints with prefixes for readability.
            for k, v in elite.genome.items():
                row[f"x.{k}"] = v
            for k, v in elite.features.items():
                row[f"feat.{k}"] = v
            for k, v in elite.constraints.items():
                row[f"constr.{k}"] = v

            records.append(row)
        return records

    def copy(self) -> "Archive":
        """Create a deep copy of the archive (structure + elites)."""
        # Recreate an empty archive with the same configuration.
        arc = Archive(
            feature_names=self.feature_names,
            feature_bounds=self.bounds,
            feature_bins={name: np.array(edges, dtype=float).copy() for name, edges in self.edges.items()},
            minimize=self.minimize,
            constraint_tolerance=self.constraint_tolerance,
        )

        # Copy each elite (including genome/constraints) to avoid shared references.
        arc._cells = {
            tuple(int(i) for i in idx): Elite(
                genome=deepcopy(elite.genome),
                objective=float(elite.objective),
                features=dict(elite.features),
                constraints=dict(elite.constraints),
                bin_index=tuple(int(i) for i in elite.bin_index),
            )
            for idx, elite in self._cells.items()
        }
        return arc


@dataclass
class ArchiveSnapshot:
    """Serializable snapshot of a QD archive at a given iteration/generation.

    A snapshot stores both:
    - metadata (generation, evaluations, coverage, etc.)
    - the archive content needed to reconstruct the map later

    This is used for post-treatment, e.g. plotting the map at iteration 100.
    """

    generation: int
    evaluations: int
    feature_names: List[str]
    bounds: Dict[str, Tuple[float, float]]
    edges: Dict[str, List[float]]
    n_bins_per_dim: List[int]
    minimize: bool
    constraint_tolerance: float
    cells: Dict[Tuple[int, ...], Dict[str, Any]]
    archive_size: int
    coverage: float
    qd_score: float

    @classmethod
    def from_archive(
        cls,
        archive: Archive,
        *,
        generation: int,
        evaluations: int,
        qd_score: Optional[float] = None,
    ) -> "ArchiveSnapshot":
        """Capture a snapshot from a live :class:`Archive` instance."""
        # Serialize each elite as a dict.
        cells = {
            tuple(int(i) for i in idx): elite.to_dict()
            for idx, elite in archive.items()
        }

        # Store plain-Python copies of NumPy structures (easier to inspect/save).
        return cls(
            generation=int(generation),
            evaluations=int(evaluations),
            feature_names=list(archive.feature_names),
            bounds={k: (float(v[0]), float(v[1])) for k, v in archive.bounds.items()},
            edges={k: [float(x) for x in np.asarray(v, dtype=float).tolist()] for k, v in archive.edges.items()},
            n_bins_per_dim=[int(n) for n in archive.n_bins_per_dim],
            minimize=bool(archive.minimize),
            constraint_tolerance=float(archive.constraint_tolerance),
            cells=cells,
            archive_size=int(archive.size),
            coverage=float(archive.coverage),
            qd_score=float(archive.qd_score(offset=0.0) if qd_score is None else qd_score),
        )

    def to_archive(self) -> Archive:
        """Reconstruct an :class:`Archive` object from this snapshot.

        The returned archive can be used for plotting and analysis.
        """
        archive = Archive(
            feature_names=self.feature_names,
            feature_bounds=self.bounds,
            feature_bins={name: list(edges) for name, edges in self.edges.items()},
            minimize=self.minimize,
            constraint_tolerance=self.constraint_tolerance,
        )

        # Rebuild the internal bin -> elite mapping.
        archive._cells = {
            tuple(int(i) for i in idx): Elite.from_dict(elite_dict)
            for idx, elite_dict in self.cells.items()
        }
        return archive

    def to_dict(self) -> Dict[str, Any]:
        """Convert snapshot to plain Python data (JSON-friendly structure).

        Note: JSON does not support tuple keys, so cells are stored as a list of
        records with an explicit "bin_index" field.
        """
        return {
            "generation": self.generation,
            "evaluations": self.evaluations,
            "feature_names": list(self.feature_names),
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in self.bounds.items()},
            "edges": {k: [float(x) for x in v] for k, v in self.edges.items()},
            "n_bins_per_dim": list(self.n_bins_per_dim),
            "minimize": self.minimize,
            "constraint_tolerance": self.constraint_tolerance,
            "cells": [
                {"bin_index": list(idx), "elite": deepcopy(elite)}
                for idx, elite in self.cells.items()
            ],
            "archive_size": self.archive_size,
            "coverage": self.coverage,
            "qd_score": self.qd_score,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArchiveSnapshot":
        """Rebuild a snapshot from :meth:`to_dict` output."""
        cells: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        for item in data["cells"]:
            idx = tuple(int(i) for i in item["bin_index"])
            cells[idx] = deepcopy(dict(item["elite"]))

        return cls(
            generation=int(data["generation"]),
            evaluations=int(data["evaluations"]),
            feature_names=list(data["feature_names"]),
            bounds={str(k): (float(v[0]), float(v[1])) for k, v in dict(data["bounds"]).items()},
            edges={str(k): [float(x) for x in v] for k, v in dict(data["edges"]).items()},
            n_bins_per_dim=[int(n) for n in data["n_bins_per_dim"]],
            minimize=bool(data["minimize"]),
            constraint_tolerance=float(data["constraint_tolerance"]),
            cells=cells,
            archive_size=int(data["archive_size"]),
            coverage=float(data["coverage"]),
            qd_score=float(data["qd_score"]),
        )

    def save_json(self, path: str | Path) -> str:
        """Save this snapshot to a JSON file.

        Args:
            path: Destination file path.

        Returns:
            The path as a string (useful for logging).
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return str(p)

    @classmethod
    def load_json(cls, path: str | Path) -> "ArchiveSnapshot":
        """Load a snapshot/checkpoint from a JSON file created by :meth:`save_json`."""
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Snapshot JSON must contain an object/dict, got {type(data)!r}")
        return cls.from_dict(data)

    def plot(
        self,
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
        """Plot this snapshot as a QD map (1D/2D), like a result snapshot.

        This is convenient for plotting saved checkpoint files:
            snap = ArchiveSnapshot.load_json("checkpoint.json")
            snap.plot(cmap="viridis", log_scale=False)
        """
        from .viz import plot_archive

        archive = self.to_archive()
        if title is None:
            title = (
                f"QD map at iteration {int(self.generation)} | "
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

    @classmethod
    def plot_json(
        cls,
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
        """Load a snapshot/checkpoint JSON file and plot its QD map.

        Example:
            ArchiveSnapshot.plot_json("checkpoints/qd_00100.json", cmap="viridis", log_scale=True)
        """
        snap = cls.load_json(path)
        return snap.plot(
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
