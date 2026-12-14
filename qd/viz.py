"""Plotting helpers for MAP-Elites archives and convergence curves.

This module contains small visualization utilities used by the examples:

- :func:`plot_archive`       : plot a 1D or 2D QD map
- :func:`plot_archive_2d`    : plot a 2D feature map (heatmap-like grid)
- :func:`plot_archive_1d`    : plot a 1D feature map (bar chart)
- :func:`plot_convergence`   : plot QD score / coverage over iterations

Matplotlib is imported lazily (only when plotting is requested) so the rest of
the package can be used in environments where matplotlib is not installed.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np


def _get_matplotlib():
    """Import and return matplotlib.pyplot lazily.

    Returns:
        The ``matplotlib.pyplot`` module.

    Raises:
        ImportError: if matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as e:  # pragma: no cover - depends on environment
        # Re-raise with a clear message for students.
        raise ImportError(
            "Plotting requires matplotlib. Install it with: pip install matplotlib"
        ) from e
    return plt


def _select_features(archive, features: Optional[Sequence[str]]) -> list[str]:
    """Choose which feature dimension(s) to plot.

    Args:
        archive: Archive-like object with ``feature_names``.
        features: User-provided feature names (None, 1 name, or 2 names).

    Returns:
        A list of 1 or 2 feature names.

    Raises:
        ValueError: if the number of features is ambiguous or unsupported.
        KeyError: if a requested feature name does not exist.
    """
    # If user did not specify features, infer from archive dimensionality.
    if features is None:
        if len(archive.feature_names) == 1:
            return [archive.feature_names[0]]
        if len(archive.feature_names) == 2:
            return list(archive.feature_names)
        raise ValueError(
            "Archive has more than 2 features. Specify features=['f1', 'f2'] (or one feature)."
        )

    # Normalize to list and validate names.
    names = list(features)
    for name in names:
        if name not in archive.feature_names:
            raise KeyError(f"Unknown feature '{name}'. Available: {archive.feature_names}")

    # This simple plotting helper only supports 1D or 2D maps.
    if len(names) not in (1, 2):
        raise ValueError("plot supports 1 or 2 features")
    return names


def plot_archive(
    archive,
    features: Optional[Sequence[str]] = None,
    *,
    ax: Any = None,
    cmap: Any = "plasma",
    norm: Any = None,
    log_scale: bool = False,
    show: bool = False,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    colorbar: bool = True,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_empty: bool = True,
    empty_color: str = "#f2f2f2",
    annotate_best: bool = False,
):
    """Plot a MAP-Elites archive (1D or 2D feature space).

    This is a convenience wrapper that dispatches to:
    - :func:`plot_archive_1d` for 1 feature
    - :func:`plot_archive_2d` for 2 features

    Args:
        archive: Archive object (or snapshot-reconstructed archive).
        features: One or two feature names to plot. If None, inferred automatically
            when the archive has 1 or 2 features.
        ax: Existing matplotlib axes to draw on (optional).
        cmap: Matplotlib colormap name or colormap object used for objective values (2D plot).
        norm: Optional matplotlib normalization object (2D plot), e.g. ``LogNorm()``.
        log_scale: If True, use logarithmic colormap normalization (2D plot).
            Requires strictly positive objective values in filled bins.
        show: If True, display the figure with ``plt.show()``.
        save_path: Optional file path to save the figure (e.g. ``"map.pdf"``).
        title: Optional plot title.
        colorbar: Whether to draw a colorbar (2D plot).
        vmin: Minimum value for color scaling (2D plot).
        vmax: Maximum value for color scaling (2D plot).
        show_empty: Whether to draw a background color for empty bins (2D plot).
        empty_color: Background color for empty bins (2D plot).
        annotate_best: Whether to mark the best elite on the plot.

    Returns:
        (fig, ax): Matplotlib figure and axes.
    """
    # Select/validate which feature(s) to display.
    names = _select_features(archive, features)

    # 1D plot (bar chart over one feature axis).
    if len(names) == 1:
        return plot_archive_1d(
            archive,
            names[0],
            ax=ax,
            show=show,
            save_path=save_path,
            title=title,
            annotate_best=annotate_best,
        )

    # 2D plot (heatmap-like QD map).
    return plot_archive_2d(
        archive,
        names[0],
        names[1],
        ax=ax,
        cmap=cmap,
        norm=norm,
        log_scale=log_scale,
        show=show,
        save_path=save_path,
        title=title,
        colorbar=colorbar,
        vmin=vmin,
        vmax=vmax,
        show_empty=show_empty,
        empty_color=empty_color,
        annotate_best=annotate_best,
    )


def plot_archive_2d(
    archive,
    x_feature: str,
    y_feature: str,
    *,
    ax: Any = None,
    cmap: Any = "plasma",
    norm: Any = None,
    log_scale: bool = False,
    show: bool = False,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    colorbar: bool = True,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_empty: bool = True,
    empty_color: str = "#f2f2f2",
    annotate_best: bool = False,
):
    """Plot a 2D QD map for two selected feature dimensions.

    The archive bins are displayed as a grid. Each filled bin is colored by the
    objective value of the elite stored in that bin.

    Args:
        archive: Archive to plot.
        x_feature: Feature name used on the x-axis.
        y_feature: Feature name used on the y-axis.
        ax: Optional matplotlib axes.
        cmap: Matplotlib colormap name or colormap object for objective values.
        norm: Optional matplotlib normalization object (e.g. ``LogNorm()``).
        log_scale: If True, use logarithmic colormap normalization.
            Requires strictly positive objective values in filled bins.
        show: Whether to call ``plt.show()``.
        save_path: Optional output path for the figure.
        title: Optional plot title.
        colorbar: Whether to display a colorbar.
        vmin: Optional minimum color scale.
        vmax: Optional maximum color scale.
        show_empty: Whether to paint empty bins with ``empty_color``.
        empty_color: Color used for empty bins.
        annotate_best: If True, mark the global best elite with a red star.

    Returns:
        (fig, ax): Matplotlib figure and axes.
    """
    plt = _get_matplotlib()

    # Validate requested feature names.
    if x_feature not in archive.feature_names or y_feature not in archive.feature_names:
        raise KeyError("Selected features must exist in the archive")

    # Find which archive dimensions correspond to the selected plot axes.
    ix = archive.feature_names.index(x_feature)
    iy = archive.feature_names.index(y_feature)

    # Number of bins and bin edges for both axes.
    nx = archive.n_bins_per_dim[ix]
    ny = archive.n_bins_per_dim[iy]
    x_edges = archive.edges[x_feature]
    y_edges = archive.edges[y_feature]

    # Create a 2D grid filled with NaN (NaN = empty bin for plotting).
    # Shape is (ny, nx) because pcolormesh expects rows = y, columns = x.
    grid = np.full((ny, nx), np.nan, dtype=float)

    # Fill the grid with objective values of stored elites.
    for elite in archive.elites():
        # Bin index is stored in archive feature order.
        bx = elite.bin_index[ix]
        by = elite.bin_index[iy]

        # Defensive bounds check (should always pass for valid elites).
        if 0 <= bx < nx and 0 <= by < ny:
            grid[by, bx] = elite.objective

    # Create a figure/axes if none was provided.
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(7, 5.5))
    else:
        fig = ax.figure

    # Optionally draw a uniform background so empty bins are visible.
    if show_empty:
        bg = np.zeros((ny, nx), dtype=float)
        ax.pcolormesh(
            x_edges,
            y_edges,
            bg,
            cmap=_solid_cmap(empty_color),
            shading="flat",
            vmin=0,
            vmax=1,
        )

    # Mask NaN values so empty bins remain transparent over the background.
    masked = np.ma.masked_invalid(grid)

    # Optional log-scale colormap normalization.
    if norm is None and log_scale:
        # Import lazily to keep matplotlib optional.
        from matplotlib.colors import LogNorm  # type: ignore

        positive = masked.compressed()
        positive = positive[positive > 0]
        if positive.size == 0:
            raise ValueError("log_scale=True requires strictly positive objective values in filled bins")
        vmin_eff = float(np.min(positive)) if vmin is None else float(vmin)
        vmax_eff = float(np.max(positive)) if vmax is None else float(vmax)
        if vmin_eff <= 0 or vmax_eff <= 0:
            raise ValueError("log_scale=True requires vmin/vmax > 0")
        norm = LogNorm(vmin=vmin_eff, vmax=vmax_eff)
        vmin = None
        vmax = None
    elif norm is not None and (vmin is not None or vmax is not None):
        # Matplotlib does not allow vmin/vmax together with norm.
        vmin = None
        vmax = None

    mesh = ax.pcolormesh(x_edges, y_edges, masked, cmap=cmap, norm=norm, shading="flat", vmin=vmin, vmax=vmax)

    # Axis labels.
    ax.set_xlabel(x_feature)
    ax.set_ylabel(y_feature)

    # Default title includes useful archive stats for students.
    if title is None:
        title = (
            f"QD map ({'min' if archive.minimize else 'max'} objective) | "
            f"coverage={archive.coverage:.2%} | filled={archive.size}/{archive.capacity}"
        )
    ax.set_title(title)

    # Add a colorbar to interpret objective values.
    if colorbar:
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label("objective")

    # Optionally mark the best elite on the map.
    if annotate_best:
        best = archive.best()
        if best is not None:
            x = best.features.get(x_feature)
            y = best.features.get(y_feature)
            if x is not None and y is not None:
                ax.scatter([x], [y], c="red", s=40, marker="*", label="best")
                ax.legend(loc="best")

    # Set plot limits to feature bounds/edges.
    ax.set_xlim(float(x_edges[0]), float(x_edges[-1]))
    ax.set_ylim(float(y_edges[0]), float(y_edges[-1]))
    fig.tight_layout()

    # Save and/or show.
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax


def plot_archive_1d(
    archive,
    feature: str,
    *,
    ax: Any = None,
    show: bool = False,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    annotate_best: bool = False,
):
    """Plot a 1D QD map for a single feature dimension.

    For each bin along the selected feature, we show the objective value of the
    elite in that bin. If the archive has more than one feature but the user asks
    for a 1D plot, we collapse by keeping the best objective among elites that
    fall in the same 1D bin.
    """
    plt = _get_matplotlib()

    # Validate feature name.
    if feature not in archive.feature_names:
        raise KeyError(f"Unknown feature '{feature}'")

    # Bin geometry for the selected feature.
    idx_dim = archive.feature_names.index(feature)
    n = archive.n_bins_per_dim[idx_dim]
    edges = archive.edges[feature]
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)

    # Prepare one objective value per 1D bin (NaN = empty).
    values = np.full(n, np.nan, dtype=float)

    # Fill bins from elites. If multiple elites collapse to the same 1D bin
    # (possible when plotting one feature of a higher-dimensional archive),
    # keep the best one according to the optimization direction.
    for elite in archive.elites():
        b = elite.bin_index[idx_dim]
        if 0 <= b < n:
            current = values[b]
            if np.isnan(current) or (
                (archive.minimize and elite.objective < current)
                or ((not archive.minimize) and elite.objective > current)
            ):
                values[b] = elite.objective

    # Create figure/axes if needed.
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure

    # Plot only non-empty bins.
    mask = ~np.isnan(values)
    ax.bar(centers[mask], values[mask], width=widths[mask] * 0.95, align="center", color="#4C72B0")

    # Labels and title.
    ax.set_xlabel(feature)
    ax.set_ylabel("objective")
    if title is None:
        title = f"QD map 1D ({feature}) | coverage={archive.coverage:.2%}"
    ax.set_title(title)

    # Optionally mark the best elite's feature position.
    if annotate_best:
        best = archive.best()
        if best is not None and feature in best.features:
            ax.axvline(float(best.features[feature]), color="red", linestyle="--", linewidth=1, label="best")
            ax.legend(loc="best")

    fig.tight_layout()

    # Save and/or show.
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax


def _solid_cmap(color: str):
    """Create a one-color colormap.

    Used internally to draw the background for empty bins in 2D maps.
    """
    from matplotlib.colors import ListedColormap  # type: ignore

    return ListedColormap([color])


def _extract_history(history_like):
    """Normalize history input into a list of plain dictionaries.

    The convergence plot accepts either:
    - a :class:`~qd.map_elites.MAPElitesResult` object (has ``.history``), or
    - a raw sequence of :class:`~qd.map_elites.GenerationStats` objects / dicts.

    This helper makes plotting code simpler because it only handles one format.
    """
    # Case 1: user passed a MAPElitesResult-like object.
    if hasattr(history_like, "history"):
        history = list(history_like.history)
    else:
        # Case 2: user passed a list/sequence directly.
        history = list(history_like)

    # No data -> nothing to plot.
    if not history:
        raise ValueError("History is empty; run the algorithm first.")

    def _get(item, key):
        """Read a field from either a dict or an object attribute."""
        if isinstance(item, dict):
            return item[key]
        return getattr(item, key)

    # Convert all records to a consistent dictionary format.
    records = []
    for item in history:
        records.append(
            {
                "generation": int(_get(item, "generation")),
                "evaluations": int(_get(item, "evaluations")),
                "coverage": float(_get(item, "coverage")),
                "qd_score": float(_get(item, "qd_score")),
                "best_objective": _get(item, "best_objective"),
                "archive_size": int(_get(item, "archive_size")),
            }
        )
    return records


def plot_convergence(
    result,
    *,
    ax: Any = None,
    show: bool = False,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    x_axis: str = "generation",
    show_best_objective: bool = False,
):
    """Plot convergence curves for a MAP-Elites run.

    The main plot shows:
    - QD score over time (left y-axis)
    - coverage (%) over time (right y-axis)

    Optionally, a second subplot can show the best objective over time.

    Args:
        result: MAPElitesResult or a sequence of GenerationStats/dicts.
        ax: Optional matplotlib axes for the QD-score curve. If provided, the
            coverage curve is drawn on a twin y-axis on the same axes.
        show: If True, display the figure.
        save_path: Optional path to save the figure.
        title: Optional plot title.
        x_axis: Which x-axis to use: ``"generation"`` or ``"evaluations"``.
        show_best_objective: If True, add a subplot with best objective history.

    Returns:
        (fig, axes)
        - axes is ``(ax_qd, ax_cov)`` when ``show_best_objective`` is False
        - axes is ``(ax_qd, ax_cov, ax_best)`` when True and a best-objective
          subplot was created.
    """
    plt = _get_matplotlib()

    # Normalize history records (works for MAPElitesResult or raw lists).
    records = _extract_history(result)

    # Validate x-axis choice.
    if x_axis not in {"generation", "evaluations"}:
        raise ValueError("x_axis must be 'generation' or 'evaluations'")

    # Extract arrays for plotting.
    x = np.array([r[x_axis] for r in records], dtype=float)
    coverage = np.array([r["coverage"] for r in records], dtype=float)
    qd_score = np.array([r["qd_score"] for r in records], dtype=float)
    best_obj = [r["best_objective"] for r in records]  # may contain None values

    # Create figure/axes.
    created = ax is None
    if show_best_objective:
        if created:
            # Two stacked subplots: (QD+coverage) on top, best objective below.
            fig, (ax_qd, ax_best) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True)
        else:
            # If caller provided an axes, keep it simple and draw only the main plot.
            fig = ax.figure
            ax_qd = ax
            ax_best = None
    else:
        if created:
            fig, ax_qd = plt.subplots(figsize=(7.5, 4.5))
        else:
            fig = ax.figure
            ax_qd = ax
        ax_best = None

    # Colors chosen for readability.
    color_qd = "#1f77b4"   # blue
    color_cov = "#d62728"  # red

    # --- Plot QD score (left y-axis) ---
    line_qd = ax_qd.plot(
        x,
        qd_score,
        color=color_qd,
        marker="o",
        markersize=3,
        linewidth=1.8,
        label="QD score",
    )
    ax_qd.set_xlabel("Generation" if x_axis == "generation" else "Evaluations")
    ax_qd.set_ylabel("QD score", color=color_qd)
    ax_qd.tick_params(axis="y", labelcolor=color_qd)
    ax_qd.grid(True, alpha=0.3)

    # --- Plot coverage (right y-axis) ---
    ax_cov = ax_qd.twinx()
    line_cov = ax_cov.plot(
        x,
        coverage * 100.0,  # convert fraction [0,1] to percentage
        color=color_cov,
        marker="s",
        markersize=3,
        linewidth=1.5,
        linestyle="--",
        label="Coverage (%)",
    )
    ax_cov.set_ylabel("Coverage (%)", color=color_cov)
    ax_cov.tick_params(axis="y", labelcolor=color_cov)

    # Coverage is naturally in [0, 100], keep a small top margin.
    ymax_cov = max(100.0, float(np.nanmax(coverage) * 100.0) * 1.05 if len(coverage) else 100.0)
    ax_cov.set_ylim(0, ymax_cov)

    # Build a combined legend for both lines.
    lines = line_qd + line_cov
    labels = [l.get_label() for l in lines]
    ax_qd.legend(lines, labels, loc="best")

    # Title.
    if title is None:
        title = "MAP-Elites convergence"
    ax_qd.set_title(title)

    # --- Optional best-objective subplot ---
    if show_best_objective and ax_best is not None:
        # Filter out None values (can happen before any feasible elite exists).
        valid = [(xi, yi) for xi, yi in zip(x, best_obj) if yi is not None]
        if valid:
            xb, yb = zip(*valid)
            ax_best.plot(
                xb,
                yb,
                color="#2ca02c",
                marker="o",
                markersize=3,
                linewidth=1.5,
                label="Best objective",
            )
        ax_best.set_xlabel("Generation" if x_axis == "generation" else "Evaluations")
        ax_best.set_ylabel("Best objective")
        ax_best.grid(True, alpha=0.3)
        ax_best.legend(loc="best")

    fig.tight_layout()

    # Save and/or show.
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()

    # Return axes in a consistent shape.
    if ax_best is not None:
        return fig, (ax_qd, ax_cov, ax_best)
    return fig, (ax_qd, ax_cov)
