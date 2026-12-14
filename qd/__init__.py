"""Public package interface for the small MAP-Elites teaching codebase.

This package provides a lightweight implementation of MAP-Elites (Algorithm 2
style from the paper context used in this project) for:

- mixed variable types (continuous, integer/discrete ordered, categorical),
- constrained optimization (inequality constraints g(x) <= tolerance),
- Quality-Diversity archives over one or more feature dimensions.

The goal is pedagogical: keep the API small and the code readable.

Main classes/functions exposed at package level
----------------------------------------------
- ``MAPElites``            : the optimizer (main entry point)
- ``MAPElitesResult``      : result object returned by ``MAPElites.run()``
- ``GenerationStats``      : per-generation statistics stored in history
- ``SearchSpace``          : mixed-variable search-space container
- ``Continuous``           : continuous variable definition
- ``Integer``              : ordered integer/discrete variable definition
- ``Categorical``          : categorical variable definition
- ``Archive``              : QD archive data structure
- ``Elite``                : one stored solution in the archive
- ``ArchiveSnapshot``      : serializable copy of an archive at one iteration
- ``plot_archive``         : plot a 1D/2D QD map
- ``plot_convergence``     : plot QD-score/coverage curves

Typical usage
-------------
    from qd import Continuous, Integer, Categorical, MAPElites

    result = MAPElites(...).run()
    result.plot(...)
"""

# Re-export the main classes/functions so users can import from `qd` directly.
from .archive import Archive, ArchiveSnapshot, Elite
from .map_elites import GenerationStats, MAPElites, MAPElitesResult
from .space import Categorical, Continuous, Integer, SearchSpace
from .viz import plot_archive, plot_convergence

# Explicit export list (controls `from qd import *` and documents the public API).
__all__ = [
    "Archive",
    "ArchiveSnapshot",
    "Elite",
    "MAPElites",
    "MAPElitesResult",
    "GenerationStats",
    "Categorical",
    "Continuous",
    "Integer",
    "SearchSpace",
    "plot_archive",
    "plot_convergence",
]
