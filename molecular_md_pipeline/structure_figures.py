"""Render the selected docking pose and MD ligand–residue contact views."""
from __future__ import annotations

from pathlib import Path
import tempfile
from typing import NamedTuple

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
from PIL import Image

from advanced_figures import save_figure
from advanced_trajectory import csv_table, gro_atoms


def pdb_atoms(path, ids):
    lines = [line for line in path.read_text().splitlines() if line.startswith(("ATOM  ", "HETATM"))]
    if len(lines) != len(ids):
        raise ValueError("Representative PDB and solute index contain different numbers of atoms")
    coords = np.asarray([[float(line[i:i+8]) for i in (30, 38, 46)] for line in lines])
    return dict(zip(ids, coords))


def frame_hbonds(data, frame_time):
    if "hbonds_extended" not in data:
        return set()
    times, _, _, frames = data["hbonds_extended"]
    nearest = int(np.argmin(abs(times - frame_time)))
    return frames[nearest] if abs(times[nearest] - frame_time) <= .01 else set()


CONTACT_COLOR = "#0c828f"
HBOND_COLOR = "#319168"
HEME_COLOR = "#70439a"
HEME_IRON_COLOR = "#4c275d"
CONTACT_CUTOFF_A = 4.0


class PocketContact(NamedTuple):
    label: str
    receptor: object
    ligand: object
    distance: float
    hydrogen_bond: bool


def pocket_contacts_for_view(receptor, ligand, hbond_pairs):
    """Keep the closest pair per residue, prioritizing assigned MD hydrogen bonds."""
    ligand_xyz = np.array([atom.coord for atom in ligand])
    ligand_by_id = {atom.id: i for i, atom in enumerate(ligand)}
    hbonds_by_receptor = {}
    for first, second in hbond_pairs:
        lig, rec = (first, second) if first in ligand_by_id else (second, first)
        hbonds_by_receptor.setdefault(rec, []).append(ligand_by_id[lig])
    contacts = {}
    for atom in receptor:
        distances = np.linalg.norm(ligand_xyz - atom.coord, axis=1)
        assigned = hbonds_by_receptor.get(atom.id, [])
        i = min(assigned, key=distances.__getitem__) if assigned else int(distances.argmin())
        distance = float(distances[i])
        if distance > CONTACT_CUTOFF_A and not assigned:
            continue
        key = (atom.chain, atom.resi, atom.resn)
        rank = (not assigned, distance, atom.id, i)
        if key not in contacts or rank < contacts[key][0]:
            label = f"{atom.resn}-{atom.resi}"
            if atom.chain:
                label = f"{atom.chain}:{label}"
            contacts[key] = (rank, PocketContact(label, atom, ligand[i], distance, bool(assigned)))
    return [record for _, record in sorted(contacts.values(), key=lambda row: row[0])]


def render_layer(cmd, folder, dimensions):
    path = folder / "layer.png"
    cmd.png(str(path), width=dimensions[0], height=dimensions[1], ray=1, quiet=1)
    with Image.open(path) as rendered:
        return rendered.convert("RGBA")


def compose_layers(size, *layers):
    image = Image.new("RGBA", size, "white")
    for layer, opacity in layers:
        if opacity < 1:
            layer = layer.copy()
            layer.putalpha(layer.getchannel("A").point(lambda value: round(opacity * value)))
        image.alpha_composite(layer)
    return np.asarray(image.convert("RGB"))


def marker_positions(cmd, folder, dimensions, contacts):
    """Project contact atoms with an isolated render using the active camera."""
    from pymol.cgo import COLOR, SPHERE

    codes = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1))
    markers = []
    for (_, atom), color in zip(contacts, codes):
        markers.extend([COLOR, *color, SPHERE, *atom.coord, .22])
    cmd.hide("everything", "all")
    cmd.set("ambient", 1)
    cmd.set("direct", 0)
    cmd.set("specular", 0)
    cmd.load_cgo(markers, "contact_markers", zoom=0)
    render = np.asarray(render_layer(cmd, folder, dimensions))
    rgb = render[:, :, :3] > 100
    points = []
    for (label, atom), code in zip(contacts, codes):
        rows, cols = np.where(np.all(rgb == code, axis=2) & (render[:, :, 3] > 135))
        if not len(rows):
            # Two atoms can overlap from this camera. Re-render the obscured marker alone.
            cmd.delete("contact_markers")
            cmd.load_cgo([COLOR, *code, SPHERE, *atom.coord, .22], "contact_markers", zoom=0)
            isolated = np.asarray(render_layer(cmd, folder, dimensions))
            rows, cols = np.where(isolated[:, :, 3] > 135)
        if len(rows):
            points.append((label, float(cols.mean()), float(rows.mean())))
    return points


def draw_contact_labels(ax, points, width, height):
    by_x = sorted(points, key=lambda point: point[1])
    left_count = len(by_x) // 2
    if len(by_x) == 1:
        left_count = int(by_x[0][1] < width / 2)
    for sign, group in ((-1, by_x[:left_count]), (1, by_x[left_count:])):
        group.sort(key=lambda point: point[2])
        if not group:
            continue
        ys = [float(np.clip(group[0][2], .18*height, .82*height))]
        if len(group) > 1:
            # Stack labels on each side so positions remain distinct even when atoms overlap.
            middle = np.mean([point[2] for point in group])
            half_span = height * .105 * (len(group)-1)
            middle = np.clip(middle, .13*height + half_span, .87*height - half_span)
            ys = np.linspace(middle-half_span, middle+half_span, len(group))
        for y, (label, x_atom, y_atom) in zip(ys, group):
            label_x = -.035*width if sign < 0 else 1.035*width
            ax.annotate(label, (x_atom, y_atom), (label_x, y), ha="center", va="center",
                        fontsize=9, weight="semibold", color="#284555", annotation_clip=False,
                        bbox={"boxstyle": "round,pad=.28", "fc": "white", "ec": "#a9bcc8", "lw": .65},
                        arrowprops={"arrowstyle": "-", "color": "#607b8d", "lw": .7,
                                    "shrinkA": 3, "shrinkB": 2}, zorder=5)


def pocket_view(work, time, hbonds, solute_ids):
    pdb = work / "representative_complex.pdb"
    serials = [int(line[6:11]) for line in pdb.read_text().splitlines()
               if line.startswith(("ATOM  ", "HETATM"))]
    if len(serials) != len(solute_ids) or len(set(serials)) != len(serials):
        raise ValueError("Representative structure cannot be mapped to unique PDB atom IDs")
    serial_by_index = dict(zip(solute_ids, serials, strict=True))
    pairs = [(serial_by_index[d], serial_by_index[a]) for d, a in sorted(hbonds)
             if d in serial_by_index and a in serial_by_index]
    fig, contacts = render_pocket(pdb, pairs)
    fig.text(.04, .035, f"MD representative frame · {time/1000:.3f} ns",
             fontsize=8, color="#405666")
    types = {c.hydrogen_bond for c in contacts[:6]}
    handles = [Line2D([0], [0], color=color, linestyle=(0, (3, 2)), lw=1.6, label=label)
               for kind, color, label in ((True, HBOND_COLOR, "Hydrogen bond"),
                                           (False, CONTACT_COLOR, "Heavy-atom contact ≤ 4 Å"))
               if kind in types]
    if handles:
        fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(.96, .018),
                   frameon=False, ncol=len(handles), fontsize=8)
    return save_figure(fig, work, "pocket")


def render_pocket(pdb, hbonds, *, docking=False):
    from pymol2 import PyMOL

    full_size, zoom_size = (850, 900), (1040, 830)
    with tempfile.TemporaryDirectory(prefix="pocket-render-") as stage, PyMOL() as viewer:
        folder = Path(stage)
        cmd = viewer.cmd
        cmd.load(str(pdb), "complex")
        cmd.select("ligand", "complex and resn LIG and not hydro")
        cmd.select("receptor_atoms", "complex and not resn LIG+HEM")
        cmd.select("heme", "complex and resn HEM and not hydro")
        has_heme = bool(cmd.count_atoms("heme"))
        ligand = cmd.get_model("ligand").atom
        if not ligand:
            raise ValueError("LIG has no heavy atoms in the pocket structure")
        ligand_serials = {atom.id for atom in ligand}
        receptor = cmd.get_model("receptor_atoms and not hydro").atom
        receptor_serials = {atom.id for atom in receptor}
        pairs = [(first, second) for first, second in hbonds
                 if (first in ligand_serials and second in receptor_serials)
                 or (second in ligand_serials and first in receptor_serials)]
        contacts = pocket_contacts_for_view(receptor, ligand, pairs)
        displayed = contacts[:6]
        focus_ids = "+".join(str(contact.receptor.id) for contact in displayed)
        cmd.select("focus", f"(byres (receptor_atoms and id {focus_ids})) and not hydro" if focus_ids else "none")
        cmd.set_color("protein_blue", [.59, .71, .80])
        cmd.set_color("ligand_orange", [.97, .45, .08])
        cmd.set_color("residue_charcoal", [.20, .27, .34])
        cmd.set_color("pocket_surface", [.51, .68, .77])
        cmd.set_color("distance_teal", list(to_rgb(CONTACT_COLOR)))
        cmd.set_color("bond_green", list(to_rgb(HBOND_COLOR)))
        cmd.color("protein_blue", "receptor_atoms")
        cmd.color("residue_charcoal", "focus and elem C")
        cmd.color("ligand_orange", "ligand and elem C")
        cmd.color("red", "elem O")
        cmd.color("marine", "elem N")
        if has_heme:
            cmd.set_color("heme_purple", list(to_rgb(HEME_COLOR)))
            cmd.set_color("heme_iron", list(to_rgb(HEME_IRON_COLOR)))
            cmd.color("heme_purple", "heme and elem C")
            cmd.color("heme_iron", "heme and elem Fe")
        cmd.set("cartoon_color", "protein_blue", "receptor_atoms")
        cmd.set("surface_color", "pocket_surface", "focus")
        cmd.bg_color("white")
        cmd.set("ray_opaque_background", 0)
        cmd.set("max_threads", 1)
        cmd.set("orthoscopic", 1)
        cmd.set("ray_shadows", 0)
        cmd.set("stick_radius", .14)
        cmd.set("stick_ball_ratio", 1.17)
        cmd.viewport(*full_size)
        cmd.orient("receptor_atoms")
        cmd.zoom("receptor_atoms or ligand or resn HEM", 3.3, complete=1)

        cmd.hide("everything", "all")
        cmd.show("cartoon", "receptor_atoms")
        cmd.show("sticks", "focus or resn HEM")
        overview_context = render_layer(cmd, folder, full_size)
        cmd.hide("everything", "all")
        cmd.show("sticks", "focus or ligand")
        region = np.asarray(render_layer(cmd, folder, full_size))[:, :, 3]
        cmd.hide("everything", "all")
        cmd.show("sticks", "ligand")
        cmd.set("stick_radius", .32)
        overview_ligand = render_layer(cmd, folder, full_size)
        full = compose_layers(full_size, (overview_context, .82), (overview_ligand, 1))

        cmd.set("stick_radius", .14)
        cmd.viewport(*zoom_size)
        # Fit the cofactor as well as the ligand and contacts so it stays in view.
        if has_heme:
            heme_plane = "heme and name NA+NB+NC+ND"
            if docking and cmd.count_atoms(heme_plane) == 4:
                cmd.orient(heme_plane)
            cmd.zoom("focus or ligand or heme", 2.0, complete=1)
        else:
            cmd.zoom("focus or ligand", 1.25, complete=1)
        cmd.hide("everything", "all")
        cmd.show("cartoon", "receptor_atoms")
        zoom_backdrop = render_layer(cmd, folder, zoom_size)
        cmd.hide("everything", "all")
        cmd.show("surface", "focus")
        zoom_surface = render_layer(cmd, folder, zoom_size)
        cmd.hide("everything", "all")
        layers = [(zoom_backdrop, .23), (zoom_surface, .16)]
        if has_heme:
            cmd.show("sticks", "heme")
            cmd.show("spheres", "heme and elem Fe")
            cmd.set("sphere_scale", .24, "heme and elem Fe")
            cmd.set("stick_radius", .19)
            layers.append((render_layer(cmd, folder, zoom_size), 1))
            cmd.hide("everything", "all")
            cmd.set("stick_radius", .14)
        cmd.show("sticks", "focus")
        for index, contact in enumerate(displayed, 1):
            name = f"contact_{index}"
            cmd.distance(name, f"complex and id {contact.receptor.id}", f"complex and id {contact.ligand.id}",
                         cutoff=contact.distance + .05, mode=0, quiet=1)
            cmd.set("dash_color", "bond_green" if contact.hydrogen_bond else "distance_teal", name)
            cmd.set("dash_radius", .07, name)
            cmd.set("dash_length", .26, name)
            cmd.set("dash_gap", .17, name)
            cmd.hide("labels", name)
        zoom_contact = render_layer(cmd, folder, zoom_size)
        cmd.hide("everything", "all")
        cmd.show("sticks", "ligand")
        cmd.set("stick_radius", .32)
        zoom_ligand = render_layer(cmd, folder, zoom_size)
        zoom = compose_layers(zoom_size, *layers, (zoom_contact, 1), (zoom_ligand, 1))
        points = marker_positions(cmd, folder, zoom_size, [(c.label, c.receptor) for c in displayed]) if displayed else []

    fig = plt.figure(figsize=(10.4, 7.25 if docking else 5.25))
    grid = fig.add_gridspec(1, 2, width_ratios=(1, 1.38), left=.025, right=.975,
                           top=.84 if docking else .9, bottom=.35 if docking else .095, wspace=.08)
    axes = [fig.add_subplot(grid[0, column]) for column in range(2)]
    axes[0].imshow(full)
    axes[1].imshow(zoom)
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    axes[0].axis("off")
    for spine in axes[1].spines.values():
        spine.set_linestyle((0, (4, 3)))
        spine.set_linewidth(.7)
        spine.set_color("#627681")
    width, height = zoom_size
    axes[1].set_xlim(-.145*width, 1.145*width)
    draw_contact_labels(axes[1], points, width, height)
    if has_heme:
        axes[1].legend(handles=[Line2D([0], [0], color=HEME_COLOR, lw=2, label="HEM"),
                               Line2D([0], [0], color=HEME_IRON_COLOR, marker="o", ls="none", label="Fe")],
                       loc="lower left", ncol=2, fontsize=8, framealpha=.9)
    if not displayed:
        axes[1].text(.5, .07, "No protein heavy-atom contacts within 4 Å", transform=axes[1].transAxes,
                     ha="center", color="#405666", fontsize=8)

    rows, cols = np.where(region > 80)
    if not len(cols) or not np.asarray(overview_ligand)[:, :, 3].any():
        raise ValueError("Isolated ligand is not visible in the protein overview")
    fw, fh = full_size
    left, right = max(1, cols.min()-.055*fw), min(fw-2, cols.max()+.055*fw)
    upper, lower = max(1, rows.min()-.05*fh), min(fh-2, rows.max()+.05*fh)
    # Crop the large camera margins while keeping the projected site box inside the overview.
    nonwhite_rows, nonwhite_cols = np.where(np.min(full, axis=2) < 235)
    if len(nonwhite_cols):
        axes[0].set_xlim(max(0, min(left, nonwhite_cols.min())-.045*fw),
                         min(fw, max(right, nonwhite_cols.max())+.045*fw))
        axes[0].set_ylim(min(fh, max(lower, nonwhite_rows.max())+.045*fh),
                         max(0, min(upper, nonwhite_rows.min())-.045*fh))
    axes[0].add_patch(Rectangle((left, upper), right-left, lower-upper, fill=False,
                                ls=(0, (4, 3)), lw=.95, color="#506875"))
    for y, corner in ((upper, (0, 1)), (lower, (0, 0))):
        fig.add_artist(ConnectionPatch(xyA=(right, y), xyB=corner, coordsA="data",
                                       coordsB="axes fraction", axesA=axes[0], axesB=axes[1],
                                       color="#687e8a", lw=.63, clip_on=False))
    fig.canvas.draw()
    for axis, title in zip(axes, ("Protein overview", "Binding-pocket close-up")):
        fig.text(axis.get_position().x0, .86 if docking else .938, title, fontsize=11, weight="semibold")
    return fig, contacts


def docking_figure(work, pose, row):
    row = dict(row)
    complex_pdb = pose / "complex_selected.pdb"
    receptor, sdf = (pose / name for name in ("receptor.pdb", "ligand_selected.sdf"))
    with tempfile.TemporaryDirectory(prefix="docking-pose-") as temporary:
        if receptor.is_file() and sdf.is_file():
            from prepare_md_poses import read_sdf, write_complex

            poses = read_sdf(sdf)
            if len(poses) != 1:
                raise ValueError(f"Expected one selected docking conformation in {sdf}")
            ligand, = poses
            if ligand.HasProp("vina_rank"):
                rank = ligand.GetProp("vina_rank")
                if row.get("rank") and int(rank) != int(row["rank"]):
                    raise ValueError(f"SDF and docking summary disagree on the selected rank in {pose}")
                row["rank"] = rank
            if not row.get("vina_score_kcal_mol") and ligand.HasProp("vina_score_kcal_mol"):
                row["vina_score_kcal_mol"] = f"{float(ligand.GetProp('vina_score_kcal_mol')):.3f}"
            pdb = Path(temporary) / "docked_complex.pdb"
            write_complex(pdb, receptor.read_text().splitlines(), ligand)
        else:
            pdb = complex_pdb
        if not pdb.is_file():
            raise FileNotFoundError(pdb)
        heme_in_pose = any(line.startswith(("ATOM  ", "HETATM")) and line[17:20] == "HEM"
                           for line in pdb.read_text().splitlines())
        fig, contacts = render_pocket(pdb, (), docking=True)
    csv_table(work / "docking_contacts.csv", ("residue", "receptor_atom", "ligand_atom", "distance_A", "shown"),
              ((c.label, c.receptor.name, c.ligand.name, f"{c.distance:.3f}", int(i < 6))
               for i, c in enumerate(contacts)))
    fig.text(.043, .953, "Selected docking pose", color="#172e3d", fontsize=16, weight="bold")
    identity = "  ·  ".join(value for value in (row.get("target"), row.get("ligand")) if value)
    fig.text(.043, .917, identity, color="#405666", fontsize=9)
    legend = Line2D([0], [0], color=CONTACT_COLOR, linestyle=(0, (3, 2)), lw=1.6)
    fig.legend([legend], ["Protein–ligand heavy-atom contact ≤ 4.0 Å"], loc="lower center",
               bbox_to_anchor=(.67, .336), frameon=False, fontsize=8)
    summary = fig.add_axes((.044, .045, .294, .27))
    summary.axis("off")
    summary.set_ylim(-.015, 1)
    nearest = row.get("minimum_distance_A", "")
    metrics = [
        ("Vina pose rank", row.get("rank") or "—"),
        ("Vina score (kcal/mol)", row.get("vina_score_kcal_mol") or "—"),
        ("Closest receptor contact (Å)", f"{float(nearest):.2f}" if nearest else "—"),
        ("Protein contact residues", str(len(contacts))),
    ]
    if heme_in_pose and row.get("heme_fe_distance_A"):
        metrics.append(("Closest HEM Fe contact (Å)", f"{float(row['heme_fe_distance_A']):.2f}"))
    elif not heme_in_pose and (row.get("heme_fe_distance_A") or (row.get("target") or "").upper().startswith("CYP2E1")):
        metrics.append(("HEM in saved pose", "Absent"))
    if row.get("contacts_under_2A"):
        metrics.append(("Atom pairs closer than 2.0 Å", str(row["contacts_under_2A"])))
    summary.set_title("Docking summary", loc="left", fontsize=10, weight="semibold", pad=3)
    for i, (name, value) in enumerate(metrics):
        y = .86 - .159*i
        summary.text(0, y, name, fontsize=8.5, color="#405666", va="center")
        summary.text(.98, y, value, fontsize=9, color="#172e3d", weight="bold", va="center", ha="right")
        summary.axhline(y-.069, linewidth=.65, color="#e3ebef")

    ax = fig.add_axes((.38, .046, .575, .269))
    ax.axis("off")
    ax.set_title("Contacts shown in the close-up", loc="left", fontsize=10, weight="semibold", pad=3)
    if contacts:
        values = [(c.label, c.receptor.name, c.ligand.name, f"{c.distance:.2f}") for c in contacts[:6]]
        table = ax.table(cellText=values, colLabels=("Residue", "Protein atom", "Ligand atom", "Distance (Å)"),
                         colWidths=(.28, .24, .24, .24), cellLoc="left", colLoc="left",
                         bbox=(0, 1 - .133*(len(values)+1), 1, .133*(len(values)+1)))
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for (i, _), cell in table.get_celld().items():
            cell.set_linewidth(0)
            cell.set_facecolor("#e4eef2" if i == 0 else "#f4f8fa" if i % 2 else "white")
            cell.set_text_props(color="#213946", weight="semibold" if i == 0 else "normal")
    else:
        ax.text(0, .85, "No protein heavy-atom contacts within 4.0 Å", fontsize=8.5, color="#405666")
    return save_figure(fig, work, "pocket")


def ligand_mapping(system, sdf, names):
    from rdkit import Chem
    import parmed

    ligand = Chem.SDMolSupplier(str(sdf), removeHs=True)[0]
    if ligand is None:
        raise ValueError("Failed to read selected ligand SDF")
    paths = [system / name for name in ("dry.prmtop", "dry.rst7")]
    if not all(path.is_file() for path in paths):
        raise ValueError("2D atom mapping requires dry.prmtop, dry.rst7 and the selected SDF")
    dry = parmed.load_file(str(paths[0]), xyz=str(paths[1]))
    ref = [atom for atom in dry.atoms if atom.residue.name == "LIG" and atom.atomic_number > 1]
    if len(ref) != ligand.GetNumAtoms() or any(names[a.idx][1:] != ("LIG", a.name) for a in ref):
        raise ValueError("Dry ligand atom order cannot be verified against the production topology")
    coord = ligand.GetConformer().GetPositions()
    target = np.asarray([(a.xx, a.xy, a.xz) for a in ref])
    d = np.linalg.norm(coord[:, None] - target[None, :], axis=2)
    matches = d.argmin(axis=1)
    if len(set(matches)) != len(ref) or np.max(d.min(axis=1)) > .05:
        raise ValueError("Selected SDF and dry topology cannot be matched by coordinates")
    if any(ligand.GetAtomWithIdx(i).GetAtomicNum() != ref[j].atomic_number for i, j in enumerate(matches)):
        raise ValueError("Element mismatch while matching ligand atoms")
    return ligand, [ref[j].idx + 1 for j in matches], dry


def contact_diagram(work, system, sdf, solute, data, frame_time):
    from rdkit.Chem import rdDepictor

    names = gro_atoms(work / "rms_reference.gro")
    coords = pdb_atoms(work / "representative_complex.pdb", solute)
    ligand, atom_map, dry = ligand_mapping(system, sdf, names)
    protein = [i for i in solute if names[i-1][1] not in {"HEM", "LIG"}]
    if not protein or any(i not in coords for i in atom_map):
        raise ValueError("Representative solute frame lacks required protein/ligand heavy atoms")
    delta = np.linalg.norm(np.asarray([coords[i] for i in atom_map])[:, None] -
                           np.asarray([coords[i] for i in protein])[None, :], axis=-1)
    best = {}
    for i, j in zip(*np.nonzero(delta <= 4.0)):
        residue = names[protein[j] - 1][:2]
        row = (delta[i, j], i, protein[j])
        if residue not in best or best[residue][0] > row[0]:
            best[residue] = row
    hbonds = frame_hbonds(data, frame_time)
    ligand_ids = {atom: i for i, atom in enumerate(atom_map)}
    hbyres = {}
    for donor, acceptor in sorted(hbonds):
        lig, rec = (donor, acceptor) if donor in ligand_ids else (acceptor, donor)
        if lig in ligand_ids and rec in coords and rec in protein:
            residue = names[rec-1][:2]
            item = (float(np.linalg.norm(coords[lig]-coords[rec])), ligand_ids[lig], rec)
            if residue not in hbyres or item[0] < hbyres[residue][0]:
                hbyres[residue] = item
    records = sorted(
        [(key, "hydrogen bond", value) for key, value in hbyres.items()] +
        [(key, "heavy-atom contact", value) for key, value in best.items() if key not in hbyres],
        key=lambda entry: (entry[1] != "hydrogen bond", entry[2][0], entry[0]),
    )
    csv_table(work / "representative_contacts.csv",
              ("residue_number", "residue_name", "interaction", "ligand_atom", "protein_atom", "distance_A"),
              ((*key, kind, names[atom_map[i]-1][2], names[rec-1][2], f"{distance:.3f}")
               for key, kind, (distance, i, rec) in records))
    rdDepictor.Compute2DCoords(ligand)
    xy = ligand.GetConformer().GetPositions()[:, :2].copy()
    xy -= xy.mean(axis=0)
    ligand_color, residue_color = "#8b16ce", "#c97800"
    colors = {7: "#1449bc", 8: "#ed2827", 9: "#35a36d", 15: "#e38922", 16: "#cc9a00", 17: "#35a36d"}
    fig, ax = plt.subplots(figsize=(8.45, 8.4), layout="constrained")

    def draw_graph(mol, points, labels, color):
        for bond in mol.GetBonds():
            start, end = points[[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()]]
            ax.plot(*np.stack((start, end)).T, color=color, lw=3.0, zorder=2)
        ax.scatter(*points.T, color=[colors.get(atom.GetAtomicNum(), "#202327") for atom in mol.GetAtoms()],
                   s=48, zorder=4)
        for text, point in zip(labels, points):
            ax.annotate(text, point, (0, 5), textcoords="offset points", ha="center",
                        fontsize=6.5, color="#293135", zorder=5)

    draw_graph(ligand, xy, [names[i-1][2] for i in atom_map], ligand_color)
    shown = records[:8]
    for sign in (-1, 1):
        side = [row for row in shown if (1 if xy[row[2][1], 0] >= 0 else -1) == sign]
        side.sort(key=lambda row: xy[row[2][1], 1])
        separation = max(3.1, np.ptp(xy[:, 1])/max(1, len(side)-1))
        positions = (np.arange(len(side)) - (len(side)-1)/2) * separation
        for center_y, (key, kind, (distance, ligand_idx, rec)) in zip(positions, side):
            residue = dry.atoms[rec-1].residue
            heavy = [atom for atom in residue.atoms if atom.atomic_number > 1]
            if any(a.idx >= len(names) or names[a.idx][1:] != (key[1], a.name) for a in heavy):
                raise ValueError("Dry and production protein residue atoms could not be matched")
            frag, ids = residue_diagram(heavy)
            points = frag.GetConformer().GetPositions()[:, :2].copy() * .9
            anchor = ids[rec-1]
            points -= points[anchor].copy()
            outward = points.mean(axis=0)
            if np.linalg.norm(outward) > 1e-6:
                theta = (0 if sign > 0 else np.pi) - np.arctan2(outward[1], outward[0])
                points = points @ np.asarray([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
            anchor_x = (xy[:, 0].max() if sign > 0 else xy[:, 0].min()) + sign*1.55
            points += (anchor_x, center_y)
            draw_graph(frag, points, [a.name for a in heavy], residue_color)
            callout = "#2a9a37" if kind == "hydrogen bond" else "#707e87"
            endpoints = np.stack((xy[ligand_idx], points[anchor]))
            ax.plot(*endpoints.T, color=callout, lw=1.15, ls="--", zorder=1)
            ax.annotate(f"{distance:.2f}", endpoints.mean(axis=0), (0,-8), textcoords="offset points",
                        color=callout, ha="center", fontsize=7, bbox={"fc": "white", "ec": "none", "pad": .2})
            ax.annotate(f"{key[1]}-{key[0]}", (points[:,0].mean(), points[:,1].min()), (0,-11),
                        textcoords="offset points", fontsize=10, color="#255d59", ha="center")
    if not shown:
        ax.text(.5, .08, "No protein heavy-atom contact within 4.0 Å", transform=ax.transAxes, ha="center")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(.12)
    ax.axis("off")
    ax.legend(handles=[Line2D([0],[0], color=ligand_color, lw=2.5, label="Ligand bond"),
                       Line2D([0],[0], color=residue_color, lw=2.5, label="Residue bond"),
                       Line2D([0],[0], color="#2a9a37", ls="--", label="Hydrogen bond (Å)"),
                       Line2D([0],[0], color="#707e87", ls="--", label="Heavy-atom contact (Å)")],
              fontsize=8, title="Legend", loc="upper center", bbox_to_anchor=(.5, -.025),
              ncol=2, frameon=False)
    return save_figure(fig, work, "interaction_2d")


def residue_diagram(heavy):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    frag = Chem.RWMol()
    ids = {atom.idx: frag.AddAtom(Chem.Atom(atom.atomic_number)) for atom in heavy}
    for atom in heavy:
        for neighbor in atom.bond_partners:
            if neighbor.idx in ids and atom.idx < neighbor.idx:
                frag.AddBond(ids[atom.idx], ids[neighbor.idx], Chem.BondType.SINGLE)
    mol = frag.GetMol()
    rdDepictor.Compute2DCoords(mol)
    return mol, ids
