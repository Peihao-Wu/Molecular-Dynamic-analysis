"""Render the six ordered figures and export the values used in the plots."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from advanced_trajectory import csv_table

PANELS = (
    ("overview", "RMSD, RMSF, Rg, hydrogen bonds, SASA and free energy", False),
    ("pocket", "Docking pose and binding-pocket close-up", True),
    ("interaction_2d", "2D ligand–residue interactions", False),
    ("conformations", "DSSP, DCCM, PCA and Ramachandran", True),
    ("hbond_timeline", "Hydrogen-bond occupancy and time spans", True),
    ("binding_energy", "MM/PBSA energy and residue contributions", True),
)
COLORS = ("#f38a00", "#d900db", "#f12538", "#00c930", "#00bed9")
FEL = LinearSegmentedColormap.from_list(
    "free_energy", ("#cf00ef", "#463cff", "#00bafe", "#13d831", "#ffec11", "#ff5a04", "#f20d08")
)


def save_figure(fig, work, key):
    number = next(i for i, (name, _, _) in enumerate(PANELS, 1) if key == name)
    path = work / f"figure_{number:02d}_{key}.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def placeholder(work, key, title, reason, landscape):
    from textwrap import fill

    fig = plt.figure(figsize=(9.6, 5.4) if landscape else (7.5, 9))
    fig.text(.07, .90, title, fontsize=17)
    fig.text(.07, .48, fill(reason, width=67), fontsize=11, color="#536271", linespacing=1.6)
    return save_figure(fig, work, key)


def clean_axis(ax, letter=None):
    if letter:
        ax.text(-.18, 1.035, letter, fontsize=20, weight="bold", transform=ax.transAxes)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=9, width=.7)
    ax.minorticks_on()
    for spine in ax.spines.values():
        spine.set_linewidth(.7)


def unavailable(ax, label="Unavailable"):
    if hasattr(ax, "zaxis"):
        ax.set_axis_off()
        ax.text2D(.5, .5, label, ha="center", transform=ax.transAxes)
    else:
        ax.text(.5, .5, label, ha="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])


def elapsed(time, start):
    return (np.asarray(time) - start) / 1000


def trace(ax, time, values, start, color, discrete=False):
    x = elapsed(time, start)
    if discrete:
        ax.fill_between(x, values, step="post", color=color, linewidth=0)
        ax.step(x, values, where="post", color="#12683a", linewidth=.9)
    else:
        ax.plot(x, values, color=color, lw=.6, alpha=.19)
        width = min(max(1, len(values) // 5), max(3, len(values) // 25))
        raw = np.pad(values, (width // 2, width - 1 - width // 2), mode="edge")
        kernel = np.hanning(width+2)[1:-1]
        ax.plot(x, np.convolve(raw, kernel/kernel.sum(), mode="valid"), color=color, lw=1.05)
    ax.set_xlabel("Time (ns)")


def paired_landscape(rmsd, rg, temperature):
    ids = np.searchsorted(rmsd[:, 0], rg[:, 0])
    ids = np.minimum(ids, len(rmsd)-1)
    previous = np.maximum(0, ids - 1)
    ids = np.where(abs(rmsd[previous, 0] - rg[:, 0]) < abs(rmsd[ids, 0] - rg[:, 0]), previous, ids)
    if len(np.unique(ids)) != len(ids) or not np.allclose(rmsd[ids, 0], rg[:, 0], atol=.01, rtol=0):
        raise ValueError("RMSD and Rg output cannot be matched one-to-one by printed time")
    coordinates = np.column_stack((rg[:, 0], rmsd[ids, 1], rg[:, 1]))
    if len(coordinates) < 12 or (np.ptp(coordinates[:, 1:], axis=0) <= 0).any():
        raise ValueError("Insufficient variable samples for the RMSD–Rg landscape")
    bins = min(40, max(8, int(np.sqrt(len(coordinates) / 3))))
    count, x, y = np.histogram2d(*coordinates[:, 1:].T, bins=bins)
    energy = np.full(count.shape, np.nan)
    occupied = count > 0
    energy[occupied] = -0.008314462618 * temperature * np.log(count[occupied] / count.max())
    return coordinates, count, x, y, energy


def landscape_surface(count, x, y, temperature):
    # Smooth frame counts before taking the logarithm. The extra bins leave
    # room for the low-density shoulders at the edge of the sampled region.
    smooth = np.pad(count, 3).astype(float)
    kernel = np.array([1, 4, 6, 4, 1]) / 16
    for axis in (0, 1):
        smooth = np.apply_along_axis(lambda a: np.convolve(a, kernel, mode="same"), axis, smooth)
    centers = [edge[0] + (np.arange(-3, len(edge) + 2) + .5) * (edge[1] - edge[0])
               for edge in (x, y)]
    dense = [np.linspace(max(0, c[0]), c[-1], 3 * len(c) - 2) for c in centers]
    smooth = np.apply_along_axis(lambda a: np.interp(dense[0], centers[0], a), 0, smooth)
    smooth = np.apply_along_axis(lambda a: np.interp(dense[1], centers[1], a), 1, smooth)
    peak = smooth.max()
    floor = min(.25, peak / 5)
    rt = .008314462618 * temperature
    ceiling = rt * np.log(peak / floor)
    return dense[0], dense[1], smooth, rt * np.log(peak / np.maximum(smooth, floor)), ceiling


def landscape_panel(fig, ax, work, rmsd, rg, temperature):
    xyz, count, x, y, energy = paired_landscape(rmsd, rg, temperature)
    xc, yc = ((a[1:] + a[:-1]) / 2 for a in (x, y))
    csv_table(work / "fel_samples.csv", ("time_ps", "RMSD_nm", "Rg_nm"), xyz)
    csv_table(work / "fel_grid.csv", ("RMSD_nm", "Rg_nm", "frames", "relative_F_kJ_mol"),
              ((xi, yi, int(count[i, j]), energy[i, j] if count[i, j] else "")
               for i, xi in enumerate(xc) for j, yi in enumerate(yc)))
    x, y, density, display, ceiling = landscape_surface(count, x, y, temperature)
    csv_table(work / "fel_display_grid.csv",
              ("RMSD_nm", "Rg_nm", "smoothed_frames", "display_F_kJ_mol", "at_display_cap"),
              ((xi, yi, density[i, j], display[i, j], int(display[i, j] >= ceiling))
               for i, xi in enumerate(x) for j, yi in enumerate(y)))
    grid_rmsd, grid_rg = np.meshgrid(x, y, indexing="ij")
    norm = Normalize(0, ceiling)
    offset = -.10 * ceiling
    ax.contourf(grid_rmsd, grid_rg, display, levels=np.linspace(0, ceiling, 24),
                zdir="z", offset=offset, cmap=FEL, norm=norm)
    ax.plot_surface(grid_rmsd, grid_rg, display, cmap=FEL, norm=norm,
                    rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax.set(xlabel="RMSD (nm)", ylabel="Rg (nm)", zlabel="Free energy (kJ mol⁻¹)",
           zlim=(offset, ceiling * 1.03), xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
    ax.view_init(elev=22, azim=-132)
    ax.set_box_aspect((1.0, .95, .91), zoom=1.10)
    ax.tick_params(labelsize=7, pad=-1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(3))
        axis.pane.set_alpha(0)
        axis.label.set_size(8)
    ax.grid(False)
    ax.text2D(.52, 1.01, "Red plateau · low-density display cap",
              ha="center", fontsize=7, color="#545454", transform=ax.transAxes)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=FEL), ax=ax, pad=.075,
                            shrink=.76, aspect=19)
    colorbar.locator = MaxNLocator(5)
    colorbar.update_ticks()
    colorbar.ax.tick_params(labelsize=8, length=2.5)
    colorbar.outline.set_visible(False)


def overview(work, data, temperature, record_issue):
    rmsd = data["protein_rmsd"]
    start = rmsd[0, 0]
    fig = plt.figure(figsize=(8.4, 9.0), layout="constrained")
    grid = fig.add_gridspec(3, 2)
    ax = [fig.add_subplot(grid[i // 2, i % 2]) for i in range(5)]
    ax.append(fig.add_subplot(grid[2, 1], projection="3d"))
    for letter, axis in zip("abcde", ax):
        clean_axis(axis, letter)
    ax[5].text2D(-.13, 1.04, "f", transform=ax[5].transAxes, fontsize=20, weight="bold")
    trace(ax[0], *rmsd.T, start, COLORS[0])
    ax[0].set(ylabel="RMSD (nm)", ylim=(0, None))
    if "rmsf" in data:
        positions, values = data["rmsf"].T
        ax[1].plot(positions, values, color=COLORS[1], lw=.85)
        window = max(2, round(len(values) * .045))
        peaks = []
        for i in np.argsort(values)[::-1]:
            if all(abs(i-p) > 2*window for p in peaks):
                peaks.append(i)
                ax[1].axvspan(positions[max(0, i-window)], positions[min(len(values)-1, i+window)],
                             color="#f8ff36", alpha=.43, zorder=0)
                if len(peaks) == 2:
                    break
        ax[1].set(xlabel="Residues", ylabel="RMSF (nm)", ylim=(0, None))
    else:
        unavailable(ax[1])
    for i, name, label, column in ((2, "rg_sampled", "Rg (nm)", 1), (4, "sasa", "SASA (nm²)", 2)):
        values = data.get(name)
        if values is None or values.shape[1] <= column:
            if values is not None:
                record_issue(f"{name}: missing the protein output selection")
            unavailable(ax[i])
            continue
        trace(ax[i], values[:, 0], values[:, column], start, COLORS[i])
        ax[i].set_ylabel(label)
        csv_table(work / f"{name}.csv", ("time_ps", label), zip(values[:, 0], values[:, column]))
    if "hbonds_extended" in data:
        times, counts, *_ = data["hbonds_extended"]
        trace(ax[3], times, counts, start, COLORS[3], discrete=True)
        upper = max(1, counts.max() + .5)
        ax[3].set(ylabel="Hbonds", ylim=(-.07 * upper, upper))
        ax[3].yaxis.set_major_locator(MaxNLocator(integer=True))
        if not counts.any():
            ax[3].text(.5, .53, "No direct protein–ligand H-bonds\nin sampled frames",
                       ha="center", va="center", fontsize=8, color="#405666", transform=ax[3].transAxes)
    else:
        ax[3].set(xlabel="Time (ns)", ylabel="Hbonds")
        unavailable(ax[3], "Hydrogen-bond analysis unavailable")
    try:
        landscape_panel(fig, ax[5], work, rmsd, data["rg_sampled"], temperature)
    except (KeyError, ValueError) as exc:
        record_issue(f"free-energy landscape: {exc}")
        unavailable(ax[5])
    return save_figure(fig, work, "overview")


def ramachandran_panels(frame, rama):
    frame.suptitle("Ramachandran", x=.02, ha="left", fontsize=11)
    axes = frame.subplots(2, 2, sharex=True, sharey=True)
    classes = ("General", "GLY", "Pre-Pro", "PRO")
    colors = ("Blues", "Oranges", "Purples", "Greens")
    edges = np.linspace(-180, 180, 73)
    centers = (edges[1:] + edges[:-1]) / 2
    contour_coords = np.r_[centers[0] - 5, centers, centers[-1] + 5]
    offsets = np.arange(-4, 5)
    weights = np.exp(-.5 * (offsets / 1.4)**2)
    weights /= weights.sum()
    levels = (.02, .05, .10, .18, .32, .52, .75, 1.001)

    for index, (axis, cls, cmap) in enumerate(zip(axes.flat, classes, colors)):
        entries = [(phi, psi) for name, phi, psi in rama if name == cls]
        angles = np.concatenate(entries, axis=1) if entries else np.empty((2, 0))
        angles = angles[:, np.isfinite(angles).all(axis=0)]
        if angles.shape[1]:
            count = np.histogram2d(*((angles + 180) % 360 - 180), bins=(edges, edges))[0]
            smooth = count
            for dimension in (0, 1):
                smooth = sum(weight * np.roll(smooth, shift, axis=dimension)
                             for shift, weight in zip(offsets, weights))
            normalized = np.pad(smooth / smooth.max(), 1, mode="wrap")
            x, y = np.nonzero((count > 0) & (smooth / smooth.max() < levels[0]))
            axis.scatter(centers[x], centers[y], s=2, color="#7b8b9a", alpha=.42, linewidths=0)
            axis.contourf(contour_coords, contour_coords, normalized.T, levels=levels, cmap=cmap)
            axis.contour(contour_coords, contour_coords, normalized.T, levels=(.10, .32, .75),
                         colors="#233c4d", linewidths=.35, alpha=.45)
        else:
            axis.text(.5, .5, "No samples", ha="center", va="center",
                      fontsize=7, color="#536271", transform=axis.transAxes)
        axis.set(title=f"{cls} · n={angles.shape[1]:,}", xlim=(-180, 180), ylim=(-180, 180),
                 xticks=(-180, 0, 180), yticks=(-180, 0, 180))
        axis.set_box_aspect(1)
        axis.title.set_size(8)
        axis.tick_params(labelsize=7, length=2)
        axis.grid(color="#e4e9ee", linewidth=.5)
        axis.set_axisbelow(True)
        if index >= 2:
            axis.set_xlabel("φ (°)", fontsize=8)
        if index % 2 == 0:
            axis.set_ylabel("ψ (°)", fontsize=8)


def conformation_figure(work, data, start):
    fig = plt.figure(figsize=(10.8, 8.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.18))
    ax = [fig.add_subplot(grid[row, col]) for row, col in ((0, 0), (0, 1), (1, 0))]
    for axis, title in zip(ax, ("DSSP", "DCCM", "PCA")):
        axis.set_title(title, loc="left", fontsize=11)
        axis.tick_params(labelsize=8)
    if "dssp" in data:
        time, dssp = data["dssp"]
        cols = ("#edefef", "#0878aa", "#16a783", "#dc5ba1")
        ax[0].pcolormesh(elapsed(time, start), np.arange(1, dssp.shape[1]+1), dssp.T,
                         shading="nearest", cmap=ListedColormap(cols), vmin=-.5, vmax=3.5)
        ax[0].set(xlabel="Time (ns)", ylabel="Residue order", ylim=(dssp.shape[1]+.5, .5))
        ax[0].legend(handles=[Patch(color=c, label=n) for c, n in zip(cols, ("Coil/PPII", "Helix", "Sheet", "Turn/Bend"))],
                     fontsize=7, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01))
        ax[0].set_title("DSSP", loc="left", fontsize=11, pad=25)
    else:
        unavailable(ax[0])
    if "conformation" not in data:
        for a in ax[1:]:
            unavailable(a)
        rama = fig.add_subplot(grid[1, 1])
        rama.set_title("Ramachandran", loc="left", fontsize=11)
        unavailable(rama)
        return save_figure(fig, work, "conformations")
    _, labels, pc, variance, dccm, rama = data["conformation"]
    n = len(labels)
    m = ax[1].imshow(dccm, extent=(.5, n+.5, .5, n+.5), origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(m, ax=ax[1], label="DCCM coefficient")
    ax[1].set(xlabel="Residue order", ylabel="Residue order")
    bins = min(35, max(8, int(np.sqrt(len(pc)))))
    density, xe, ye = np.histogram2d(*pc.T, bins=bins)
    kernel = np.asarray((1., 4., 6., 4., 1.))/16
    smooth = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 0, density)
    smooth = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 1, smooth)
    z = np.ma.masked_less(smooth.T, smooth.max()*.06)
    xc, yc = ((v[1:]+v[:-1])/2 for v in (xe, ye))
    m = ax[2].contourf(xc, yc, z, levels=11, cmap="Spectral")
    fig.colorbar(m, ax=ax[2], label="Smoothed frames per bin", pad=.035, shrink=.90)
    for point, label, symbol, color, size in zip(
        pc[[0, -1]], ("Start", "End"), ("D", "X"), ("#12264b", "#9d174d"), (136, 101)
    ):
        ax[2].scatter(*point, facecolors=color, edgecolors="white", linewidths=1.4,
                      s=size, label=label, marker=symbol, zorder=5, clip_on=False)
    ax[2].legend(fontsize=8, loc="upper right", ncol=2, framealpha=.95,
                 facecolor="white", edgecolor="#c7d1db", markerscale=.85)
    ax[2].set(xlabel=f"PC1 (nm, {variance[0]:.1f}%)", ylabel=f"PC2 (nm, {variance[1]:.1f}%)")
    ramachandran_panels(fig.add_subfigure(grid[1, 1]), rama)
    return save_figure(fig, work, "conformations")


def hydrogen_timeline(work, details, start):
    times, _, records, _ = details
    subset = records[:15]
    fig, (ax, stats) = plt.subplots(1, 2, figsize=(10, max(2.8, len(subset)*.32+1.1)),
                                    gridspec_kw={"width_ratios": (5, 1)}, layout="constrained")
    ax.set(xlabel="Time (ns)", xlim=tuple(elapsed(times[[0, -1]], start)))
    stats.axis("off")
    stats.set_title("Occupancy / longest span", color="#587085", fontsize=8)
    if not subset:
        ax.text(.5, .5, "No direct protein–ligand hydrogen bonds observed", transform=ax.transAxes, ha="center", fontsize=10)
        ax.set_yticks([])
    else:
        pad = np.min(np.diff(times)) / 1000 * .28
        for idx, row in enumerate(subset):
            label, _, _, occupancy, duration, segments = row
            color = plt.cm.viridis(.82-.65*occupancy)
            if idx % 2 == 0:
                for axis in (ax, stats):
                    axis.axhspan(idx-.5, idx+.5, color="#eef3f7", lw=0)
            for left, right in segments:
                left, right = elapsed([left, right], start)
                ax.plot([left-pad, right+pad], [idx, idx], color=color, lw=2.4, solid_capstyle="butt")
            stats.text(.06, idx, f"{occupancy:.1%}   {duration/1000:.2f} ns", color="#3a5168", va="center", fontsize=8)
        ax.set_yticks(range(len(subset)), [row[0] for row in subset], fontsize=8)
        for axis in (ax, stats):
            axis.set_ylim(len(subset)-.5, -.5)
    ax.xaxis.grid(True, color="#ccd6df", linewidth=.45)
    ax.set_axisbelow(True)
    return save_figure(fig, work, "hbond_timeline")
