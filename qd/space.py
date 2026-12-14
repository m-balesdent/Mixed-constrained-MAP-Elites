"""Search-space definitions for mixed-variable MAP-Elites.

This module defines the variable types used by the optimizer:
- :class:`Continuous`  : real-valued variable in [low, high]
- :class:`Integer`     : ordered discrete/integer variable in [low, high]
- :class:`Categorical` : unordered discrete variable (symbolic levels)

It also provides :class:`SearchSpace`, which groups several dimensions and
implements common operations needed by MAP-Elites:
- random sampling
- Latin Hypercube Sampling (LHS) for the initial Design of Experiments (DoE)
- mutation
- clipping/validation of candidate solutions

The code is intentionally explicit and dependency-light (NumPy only) so that
students can read and modify it easily.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Union

import numpy as np


@dataclass(frozen=True)
class Continuous:
    """A continuous decision variable.

    Attributes:
        name: Variable name (used as key in genome dictionaries).
        low: Lower bound (inclusive).
        high: Upper bound (inclusive for clipping/sampling purposes).
    """

    name: str
    low: float
    high: float

    def __post_init__(self) -> None:
        """Validate and normalize bounds.

        The dataclass is frozen, so we use ``object.__setattr__`` to store the
        converted float values.
        """
        # Ensure bounds define a valid non-empty interval.
        if float(self.high) <= float(self.low):
            raise ValueError(f"Continuous '{self.name}': high must be > low")

        # Store bounds as floats (even if user passed ints).
        object.__setattr__(self, "low", float(self.low))
        object.__setattr__(self, "high", float(self.high))

    @property
    def range(self) -> float:
        """Return the variable range (high - low)."""
        return self.high - self.low

    def sample(self, rng: np.random.Generator) -> float:
        """Sample a uniform random value in [low, high]."""
        # NumPy's uniform includes low and may include high due to floating-point rounding.
        return float(rng.uniform(self.low, self.high))

    def clip(self, value: float) -> float:
        """Project a value back into the allowed interval [low, high]."""
        return float(np.clip(value, self.low, self.high))

    def mutate(self, value: float, rng: np.random.Generator, sigma: float) -> float:
        """Mutate a continuous value with Gaussian noise.

        Args:
            value: Current value.
            rng: NumPy random generator.
            sigma: Mutation scale expressed as a *fraction of the variable range*.
                Example: sigma=0.1 means standard deviation = 0.1 * (high-low).

        Returns:
            Mutated value clipped to [low, high].
        """
        # Convert relative sigma (fraction of range) to an absolute standard deviation.
        scale = float(sigma) * self.range

        # Gaussian perturbation around the current value.
        mutated = float(value) + float(rng.normal(0.0, scale))

        # Keep the result inside bounds.
        return self.clip(mutated)

    def validate(self, value: Any) -> float:
        """Validate that a value is numeric and inside bounds.

        Raises:
            ValueError: if the value is outside [low, high].
        """
        v = float(value)
        if v < self.low or v > self.high:
            raise ValueError(f"Value {v} out of bounds for '{self.name}' [{self.low}, {self.high}]")
        return v


@dataclass(frozen=True)
class Integer:
    """An ordered discrete (integer) decision variable.

    This type is used for variables like number of engines, number of layers,
    etc. The order matters, which is why a distance-based mutation is useful.

    Attributes:
        name: Variable name.
        low: Minimum integer value (inclusive).
        high: Maximum integer value (inclusive).
    """

    name: str
    low: int
    high: int

    def __post_init__(self) -> None:
        """Validate integer bounds."""
        if int(self.high) < int(self.low):
            raise ValueError(f"Integer '{self.name}': high must be >= low")
        object.__setattr__(self, "low", int(self.low))
        object.__setattr__(self, "high", int(self.high))

    @property
    def levels(self) -> np.ndarray:
        """Return all admissible integer levels as a NumPy array."""
        return np.arange(self.low, self.high + 1, dtype=int)

    def sample(self, rng: np.random.Generator) -> int:
        """Sample one admissible integer level uniformly."""
        # rng.integers high bound is exclusive, so we use high + 1.
        return int(rng.integers(self.low, self.high + 1))

    def mutate(self, value: int, rng: np.random.Generator, mode: str = "distance") -> int:
        """Mutate an ordered integer/discrete value.

        Args:
            value: Current integer value.
            rng: NumPy random generator.
            mode: Mutation mode.
                - ``"distance"``: closer levels are more likely (local mutation).
                - ``"uniform"``: uniform random choice among other levels.

        Returns:
            A new integer level.

        Notes:
            The current value is excluded so mutation actually changes the gene
            (unless there is only one possible level).
        """
        levels = self.levels
        current = int(value)

        # Nothing to mutate if there is only one admissible value.
        if len(levels) == 1:
            return current

        if mode == "uniform":
            # Uniform probability for all levels except the current one.
            probs = np.ones(len(levels), dtype=float)
            probs[levels == current] = 0.0

        elif mode == "distance":
            # Distance-based mutation: nearby levels get higher probability.
            # Example for current=3, levels=[1..5] -> distances [2,1,0,1,2]
            distances = np.abs(levels - current).astype(float)

            # Simple inverse-distance kernel (add 1 to avoid division by zero).
            probs = 1.0 / (1.0 + distances)

            # Exclude the current level.
            probs[levels == current] = 0.0

            # Safety fallback (should not happen, but keeps code robust).
            if probs.sum() <= 0:
                probs = np.ones(len(levels), dtype=float)
                probs[levels == current] = 0.0
        else:
            raise ValueError(
                f"Unknown discrete mutation mode '{mode}'. Supported modes: 'distance', 'uniform'."
            )

        # Normalize probabilities to sum to 1.
        probs = probs / probs.sum()

        # Draw one level according to the categorical distribution defined by probs.
        return int(rng.choice(levels, p=probs))

    def validate(self, value: Any) -> int:
        """Validate that a value is an integer within bounds."""
        v = int(value)
        if v < self.low or v > self.high:
            raise ValueError(f"Value {v} out of bounds for '{self.name}' [{self.low}, {self.high}]")
        return v


@dataclass(frozen=True)
class Categorical:
    """An unordered categorical decision variable.

    Examples: material type, propulsion type, algorithm variant...
    There is no notion of "distance" between categories here.

    Attributes:
        name: Variable name.
        categories: Allowed category values.
    """

    name: str
    categories: Sequence[Any]

    def __post_init__(self) -> None:
        """Validate and freeze category list."""
        # Convert to tuple to make the structure immutable.
        cats = tuple(self.categories)

        if len(cats) == 0:
            raise ValueError(f"Categorical '{self.name}': categories must not be empty")

        # Duplicate categories would make sampling/mutation ambiguous.
        if len(set(cats)) != len(cats):
            raise ValueError(f"Categorical '{self.name}': categories must be unique")

        object.__setattr__(self, "categories", cats)

    @property
    def levels(self) -> List[Any]:
        """Return categories as a list (convenience API)."""
        return list(self.categories)

    def sample(self, rng: np.random.Generator) -> Any:
        """Sample one category uniformly."""
        idx = int(rng.integers(0, len(self.categories)))
        return self.categories[idx]

    def mutate(self, value: Any, rng: np.random.Generator) -> Any:
        """Mutate by picking a different category uniformly."""
        # If only one category exists, mutation has no effect.
        if len(self.categories) == 1:
            return self.categories[0]

        # Prefer a different category from the current one.
        choices = [c for c in self.categories if c != value]

        # Fallback if current value is not in categories (should not happen after validation).
        if not choices:
            choices = list(self.categories)

        idx = int(rng.integers(0, len(choices)))
        return choices[idx]

    def validate(self, value: Any) -> Any:
        """Validate that the value is one of the allowed categories."""
        if value not in self.categories:
            raise ValueError(f"Value {value!r} not in categories for '{self.name}': {self.categories}")
        return value


# Type alias used by type hints: a dimension is one of the three supported classes.
Dimension = Union[Continuous, Integer, Categorical]


class SearchSpace:
    """Mixed search space (continuous, integer/discrete ordered, categorical).

    The search space is a collection of dimensions. A candidate solution is a
    Python dictionary (called a "genome" in this code):
        {"x1": 0.3, "n_layers": 4, "material": "steel"}
    """

    def __init__(self, dimensions: Sequence[Dimension]):
        """Create a search space.

        Args:
            dimensions: Ordered list of variable definitions.
        """
        # Copy to a list so callers can pass tuples or other sequences.
        self.dimensions = list(dimensions)

        if not self.dimensions:
            raise ValueError("SearchSpace requires at least one dimension")

        # Enforce unique variable names because genomes use names as keys.
        names = [d.name for d in self.dimensions]
        if len(set(names)) != len(names):
            duplicates = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"Duplicate dimension names: {duplicates}")

        # Fast lookup by variable name.
        self._by_name: Dict[str, Dimension] = {d.name: d for d in self.dimensions}

    @property
    def names(self) -> List[str]:
        """Return variable names in the same order as dimensions."""
        return [d.name for d in self.dimensions]

    def __len__(self) -> int:
        """Number of dimensions in the search space."""
        return len(self.dimensions)

    def __getitem__(self, name: str) -> Dimension:
        """Access a dimension by name (e.g. space['x1'])."""
        return self._by_name[name]

    def sample(self, rng: np.random.Generator) -> Dict[str, Any]:
        """Sample one random genome (uniform per dimension)."""
        return {d.name: d.sample(rng) for d in self.dimensions}

    def latin_hypercube_sample(self, n: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
        """Generate an initial population using LHS for continuous variables.

        Why this method exists:
        - Algorithm 2 in the paper initializes the population using LHS.
        - For mixed spaces, we apply LHS to continuous variables and uniform
          sampling to integer/categorical variables.

        Args:
            n: Number of samples to generate.
            rng: NumPy random generator.

        Returns:
            A list of genomes (dictionaries).
        """
        if n <= 0:
            return []

        # Create n empty genomes, then fill one variable at a time.
        samples: List[Dict[str, Any]] = [dict() for _ in range(n)]

        for dim in self.dimensions:
            if isinstance(dim, Continuous):
                # --- Latin Hypercube Sampling (1D) for this continuous variable ---
                # 1) Split [0, 1] into n equal strata.
                # 2) Draw one random point in each stratum.
                # 3) Shuffle points so dimensions are combined randomly.
                bins = (np.arange(n) + rng.random(n)) / n
                rng.shuffle(bins)

                # Scale from [0, 1] to [low, high].
                values = dim.low + bins * dim.range

                # Assign one sampled value to each genome.
                for i in range(n):
                    samples[i][dim.name] = float(values[i])

            elif isinstance(dim, Integer):
                # For integer variables we use uniform random sampling over levels.
                # (A stratified scheme could also be used, but uniform is simple and clear.)
                for i in range(n):
                    samples[i][dim.name] = dim.sample(rng)

            elif isinstance(dim, Categorical):
                # Categories are unordered, so uniform sampling is the natural choice.
                for i in range(n):
                    samples[i][dim.name] = dim.sample(rng)

            else:
                # Defensive programming: helps students if they add a new type and forget to handle it.
                raise TypeError(f"Unsupported dimension type: {type(dim)!r}")

        return samples

    def clip(self, x: Dict[str, Any]) -> Dict[str, Any]:
        """Clip/normalize a genome to the search-space domain.

        Continuous values are clipped to bounds.
        Integer values are clipped to [low, high].
        Categorical values are validated (they cannot be "clipped" numerically).
        """
        out: Dict[str, Any] = {}

        for dim in self.dimensions:
            v = x[dim.name]

            if isinstance(dim, Continuous):
                out[dim.name] = dim.clip(float(v))

            elif isinstance(dim, Integer):
                # Cast to int then clip to valid range.
                out[dim.name] = int(np.clip(int(v), dim.low, dim.high))

            elif isinstance(dim, Categorical):
                # Categorical values must remain valid category labels.
                out[dim.name] = dim.validate(v)

            else:
                raise TypeError(f"Unsupported dimension type: {type(dim)!r}")

        return out

    def validate(self, x: Dict[str, Any]) -> Dict[str, Any]:
        """Validate a genome and return a cleaned copy.

        Checks:
        - all variables are present
        - each value is valid for its dimension

        Returns:
            A new dictionary with validated/normalized values.
        """
        # Detect missing keys early with a clear error message.
        missing = [name for name in self.names if name not in x]
        if missing:
            raise KeyError(f"Missing variables in genome: {missing}")

        out: Dict[str, Any] = {}
        for dim in self.dimensions:
            out[dim.name] = dim.validate(x[dim.name])
        return out
