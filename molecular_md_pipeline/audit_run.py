"""Join the status of every expected pair and identify the first blocking step."""
from pathlib import Path
import json

from workflow import keyed, rows, write_csv


def audit(run, config, out):
    vina = Path(config["vina_dir"])
    pose = Path(config["poses_dir"])
    system = Path(config["systems_dir"])
    docking = keyed(vina / "vina_docking_summary.csv")
    poses = keyed(pose / "selected_poses.csv")
    pose_errors = keyed(pose / "failed_pairs.csv")
    systems = keyed(system / "system_summary.csv")
    reports = keyed(out / "reports.csv")
    systems_status_file = run / "status/systems.json"
    systems_stage = json.loads(systems_status_file.read_text()) if systems_status_file.is_file() else {}
    prep_failures = {row["identifier"]: row["error"] for row in rows(vina / "preparation_failures.csv")}
    output = []
    for item in config["pairs"]:
        pair = item["pair"]
        d = docking.get(pair, {})
        p = poses.get(pair, {})
        s = systems.get(pair, {})
        r = reports.get(pair, {})
        status_path = run / "status/production" / f"{pair}.json"
        m = json.loads(status_path.read_text()) if status_path.is_file() else {}
        expects_md = config["produce"] or config["external_production"]
        ligand_rmsd = r.get("ligand_rmsd_available", r.get("ligand_rmsd_plotted"))
        rmsd = r.get("protein_rmsd_plotted") == "True" and ligand_rmsd == "True"
        rendered = r.get("structure_rendered") == "True"
        issue = ""
        detail = ""
        if prep := prep_failures.get(item["target"]) or prep_failures.get(item["ligand"]):
            issue, detail = "vina_input", prep
        elif (config["need_dock"] or bool(d)) and d.get("status") != "ok":
            issue, detail = "docking", d.get("detail") or f"See {run / 'logs/vina_prepare.log'} and {run / 'logs/docking.log'}"
        elif pair in pose_errors or ((config["need_pose_export"] or config["need_build"]) and not p):
            issue, detail = "pose_export", pose_errors.get(pair, {}).get("error", "Missing selected pose")
        elif (bool(s) or config["need_build"] or config["produce"]) and s.get("status") != "em_converged":
            issue, detail = "system_or_em", (s.get("message")
                or (systems_stage.get("detail") if systems_stage.get("status") == "blocked" else "")
                or f"See system_summary.csv and {run / 'logs/systems.log'}")
        elif config["produce"] and m.get("status") != "complete":
            issue, detail = m.get("phase") or "production", m.get("detail") or "Check Slurm array logs, time limit, and memory"
        elif not r.get("pdf"):
            issue, detail = "pdf", r.get("detail") or f"See {run / 'logs/reports.log'}"
        elif expects_md and (not rmsd or r.get("detail")):
            issue, detail = "trajectory_analysis", r.get("detail") or "One or both RMSD curves missing; check trajectory_data logs"
        elif expects_md and p and not rendered:
            issue, detail = "structure_image", f"See {out / 'reports.csv'}"
        output.append(dict(
            pair=pair, target=item["target"], ligand=item["ligand"],
            docking=d.get("status", ""), selected_rank=p.get("rank", ""),
            system=s.get("status", ""), md=m.get("status", ""),
            protein_rmsd=r.get("protein_rmsd_plotted", ""),
            ligand_rmsd=ligand_rmsd or "",
            pdf=r.get("pdf", ""), first_issue=issue, detail=detail,
        ))
    write_csv(out / "workflow_audit.csv", tuple(output[0]), output)
    return sum(bool(row["first_issue"]) for row in output)
