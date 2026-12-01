#!/usr/bin/env python3
"""Submit and coordinate docking, system preparation, production MD and reports."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from receptor_components import (
    INVENTORY_FIELDS, discover_protein_chain, md_recipe_for, model_receptor, read_policy, receptor_policy, template_catalog,
)

SAFE = re.compile(r"[A-Za-z0-9_.-]+\Z")


def rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def keyed(path):
    result = {}
    for row in rows(path):
        name = row["pair"]
        if name in result:
            raise ValueError(f"Duplicate pair {name} in {path}")
        result[name] = row
    return result


def write_csv(path, fields, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def existing(value, *files):
    if not value:
        return None
    path = Path(value).expanduser().resolve(strict=True)
    for filename in files:
        if not (path / filename).is_file():
            raise ValueError(f"Missing {path / filename}")
    return path


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def nonnegative_real(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and at least 0")
    return number


def positive_real(value):
    number = nonnegative_real(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return number


def count_steps(duration, timestep, label):
    steps = duration / timestep
    if not math.isfinite(steps) or not 1 <= steps < (1 << 63):
        raise ValueError(f"{label} must correspond to a valid number of GROMACS steps")
    rounded = round(steps)
    if not math.isclose(steps, rounded, rel_tol=0, abs_tol=max(1e-6, 2 * math.ulp(steps))):
        raise ValueError(f"{label} must be a whole multiple of its time step")
    return rounded


def paths(root):
    protein = root / "data/protein"
    options = [path for name in ("compouds", "compounds")
               if (path := root / "data" / name).is_dir() and any(
                   p.is_file() and p.suffix.lower() == ".sdf" for p in path.iterdir())]
    if len(options) != 1 or not protein.is_dir():
        raise ValueError("Need data/protein and exactly one populated data/compouds or data/compounds")
    receptors = sorted(p for p in protein.iterdir() if p.is_file() and p.suffix.lower() == ".pdb")
    ligands = sorted(p for p in options[0].iterdir() if p.is_file() and p.suffix.lower() == ".sdf")
    if not receptors or not ligands or any(p.stat().st_size == 0 for p in receptors + ligands):
        raise ValueError("Need nonempty PDB and SDF inputs")
    return receptors, ligands


def select_pairs(root, vina, poses, systems):
    for path in (
        vina / "vina_manifest.csv" if vina else None,
        poses / "selected_poses.csv" if poses else None,
        systems / "system_summary.csv" if systems else None,
    ):
        if path and (items := keyed(path)):
            return [{"pair": name, "target": row.get("target", ""),
                     "ligand": row.get("ligand") or name.split("__", 1)[0]}
                    for name, row in items.items()]
    receptors, ligands = paths(root)
    return [{"pair": f"{lig.stem}__{rec.stem}", "target": rec.stem, "ligand": lig.stem}
            for rec in receptors for lig in ligands]


def submit(run, config, phase, cpus, walltime, partition, dependency=None, array=None, gpu=False):
    worker = run / "code/worker.slurm"
    tag = "%A_%a" if array else "%j"
    cmd = ["sbatch", "--parsable", f"--job-name=md-{phase}", f"--partition={partition}",
           "--nodes=1", "--ntasks=1", f"--cpus-per-task={cpus}", f"--time={walltime}",
           f"--mem={config['memory']}", f"--chdir={config['root']}",
           f"--output={run}/slurm/{phase}-{tag}.out", f"--error={run}/slurm/{phase}-{tag}.err"]
    if dependency:
        cmd.append(f"--dependency=afterany:{dependency}")
    if array:
        cmd.append(f"--array={array}")
    if gpu:
        cmd.append(f"--gres={config['gres']}")
    gmxrc = config.get("md_gmxrc", config["gmxrc"]) if phase == "production" else config["gmxrc"]
    output = subprocess.check_output(cmd + [str(worker), str(worker.parent), str(run), phase,
                                            config["conda"], config["env"], gmxrc,
                                            config.get("gmx_modules", "")], text=True)
    jid = output.strip().split(";")[0]
    if not jid.isdecimal():
        raise ValueError(f"Unexpected sbatch response: {output!r}")
    return jid


def submit_remaining(run, config, prior=None):
    submitted = []
    prior_jobs = [("prepare", prior)] if prior else []
    if config["stage"] == "full" and not config["external_production"]:
        array = f"0-{len(config['pairs']) - 1}%{config['md_parallel']}"
        prior = submit(run, config, "production", config["md_threads"], config["md_time"],
                       config["md_partition"], prior, array=array, gpu=config["gpu"])
        submitted.append(("production", prior))
        write_json(run / "jobs.json", [*prior_jobs, *submitted])
        print(f"production: {prior}", flush=True)
    jid = submit(run, config, "report", config.get("report_workers", 2), config["report_time"], config["partition"], prior)
    submitted.append(("report", jid))
    write_json(run / "jobs.json", [*prior_jobs, *submitted])
    print(f"report: {jid}", flush=True)
    return submitted


def validate_paths(vina, poses, systems, pairs):
    names = {r["pair"] for r in pairs}
    manifest = keyed(vina / "vina_manifest.csv") if vina else {}
    if vina and not manifest:
        raise ValueError("Empty vina_manifest.csv")
    selected = {}
    if poses:
        pose_path = poses / "selected_poses.csv"
        selected = keyed(pose_path)
        # A filtered run can retain the full Vina and pose tables from its source run.
        if not selected or selected.keys() - (manifest.keys() if vina else names):
            raise ValueError(f"{pose_path} is empty or contains unexpected pairs")
        if not selected.keys() & names:
            raise ValueError(f"{pose_path} has no poses for the requested pairs")
    if systems:
        system_path = systems / "system_summary.csv"
        prepared = keyed(system_path)
        if not prepared or prepared.keys() - names:
            raise ValueError(f"{system_path} is empty or contains unexpected pairs")
        if poses and prepared.keys() - selected.keys():
            raise ValueError("System and pose tables disagree. Supply matching runs.")


def inspect_receptors(root, targets, policy, catalog, params, legacy):
    receptors, _ = paths(root)
    inventory = []
    for src in receptors:
        if src.stem not in targets:
            continue
        try:
            entry = receptor_policy(src, policy)
            chain = entry["chain"].replace("_", "") if "chain" in entry else discover_protein_chain(src)[0]
            # Inspect the selected atoms before resolving the legacy P450 recipe.
            _, retained, components = model_receptor(src, chain, entry, catalog)
            names = {line[17:20].strip() for line in retained}
            recipe = md_recipe_for(src.stem, params, legacy, names)
            for row in components:
                if row["action"] in {"keep", "p450_axial_cys"} and recipe:
                    row["md_recipe"] = str(recipe)
            inventory.extend(components)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[components] {src.stem}: {exc}", file=sys.stderr, flush=True)
    return inventory


def resolve_mmpbsa(root, env, stage, setting, results_dir):
    search_path = str(env / "bin") + os.pathsep + os.environ.get("PATH", "")
    if setting:
        value = os.path.expanduser(setting)
        binary = shutil.which(value, path=search_path)
        if not binary:
            raise ValueError(f"Cannot execute MM/PBSA program: {value}")
        return os.path.abspath(binary), "", ""
    if results_dir:
        return "", "", ""
    if setting == "":
        return "", "disabled", "MM/PBSA explicitly disabled by an empty MD_MMPBSA_BIN."
    if stage not in {"full", "report"}:
        return "", "not_requested", ""
    launcher = "gmx_MMPBSA_md2_local.sh"
    for candidate in (root / launcher, Path.home() / "workdir" / "md2" / launcher, "gmx_MMPBSA"):
        if binary := shutil.which(str(candidate), path=search_path):
            return os.path.abspath(binary), "", ""
    return "", "program_not_found", (
        "MM/PBSA program not found. Set MD_MMPBSA_BIN to an executable launcher or install "
        "gmx_MMPBSA in the selected Conda environment."
    )


def launch(args):
    root = args.root.resolve()
    if args.reuse_docking_from and (args.resume or args.vina_dir or args.poses_dir):
        raise ValueError("--reuse-docking-from already supplies the Vina and pose directories")
    if args.resume:
        run = args.resume.resolve(strict=True)
        config = json.loads((run / "config.json").read_text())
        if not config["produce"] or not keyed(Path(config["systems_dir"]) / "system_summary.csv"):
            raise ValueError("Resume is for a production run after system preparation")
        current = json.loads((run / "jobs.json").read_text())
        active = subprocess.check_output(["squeue", "--me", "-h", "-o", "%i"], text=True).splitlines()
        if {job for _, job in current} & {re.split(r"[_+.]", item.strip(), 1)[0] for item in active}:
            raise ValueError("Previous Slurm jobs are still active")
        if args.md_time:
            config["md_time"] = args.md_time
        write_json(run / "config.json", config)
        write_json(run / "jobs.json", submit_remaining(run, config))
        print(f"Run: {run}")
        return 0

    env = Path(os.environ["MD_ENV_PREFIX"]).expanduser().resolve()
    conda = Path(os.environ["CONDA_EXE"]).expanduser().resolve()
    shared_gmxrc = os.getenv("MD_GMXRC", str(Path.home() / "apps/gromacs-2026.4-cuda/bin/GMXRC"))
    gmxrc = Path(os.getenv("MD_GMX_CPU_RC", shared_gmxrc)).expanduser().resolve()
    md_gmxrc = Path(os.getenv("MD_GMX_GPU_RC", shared_gmxrc) if args.gpu else str(gmxrc)).expanduser().resolve()
    for path in (env / "bin/python", conda):
        if not os.access(path, os.X_OK):
            raise ValueError(f"Not executable: {path}")
    previous = None
    if args.reuse_docking_from:
        previous = json.loads((args.reuse_docking_from / "config.json").read_text())
        if not all(previous.get(key) for key in ("vina_dir", "poses_dir", "pairs")):
            raise ValueError("Previous run is missing Vina, pose or pair metadata")
        args.vina_dir = Path(previous["vina_dir"])
        args.poses_dir = Path(previous["poses_dir"])
    if args.stage == "report" and args.report_require_complete and previous:
        args.systems_dir = args.systems_dir or Path(previous["systems_dir"])
        args.production_dir = args.production_dir or Path(previous["production_dir"])
        args.temperature_k = previous.get("md_settings", {}).get("temperature_k", args.temperature_k)
        args.md_salt_m = float(previous.get("salt", args.md_salt_m))
    if args.analysis_max_frames < 12 or args.mmpbsa_frames < 3:
        raise ValueError("Use at least 12 advanced analysis frames and 3 MM/PBSA frames")
    if not 0 <= args.mmpbsa_start_fraction < 1:
        raise ValueError("--mmpbsa-start-fraction must be in [0, 1)")
    energy_dir = Path(args.mmpbsa_results_dir).expanduser().resolve(strict=True) if args.mmpbsa_results_dir else None
    if energy_dir is not None and not energy_dir.is_dir():
        raise ValueError("--mmpbsa-results-dir must be a directory")
    energy_bin, energy_status, energy_detail = resolve_mmpbsa(
        root, env, args.stage, args.mmpbsa_bin, energy_dir
    )
    if energy_bin:
        print(f"[MM/PBSA] executable: {energy_bin}", flush=True)
    elif energy_dir:
        print(f"[MM/PBSA] import: {energy_dir}", flush=True)
    elif energy_detail:
        print(f"[MM/PBSA] {energy_detail}", flush=True)
    vina = existing(args.vina_dir, "vina_manifest.csv", "vina_docking_summary.csv", "receptor_sources.csv")
    poses = existing(args.poses_dir, "selected_poses.csv")
    systems = existing(args.systems_dir, "system_summary.csv")
    external_prod = existing(args.production_dir)
    if args.stage == "report" and not any((vina, poses, systems)):
        raise ValueError("For report mode, provide --vina-dir, --poses-dir or --systems-dir")
    if systems and not poses and args.stage != "report":
        raise ValueError("When reusing systems for MD, also provide --poses-dir")
    if external_prod and args.stage != "report":
        raise ValueError("--production-dir is for --stage report")
    need_dock = not (vina or poses or systems or args.stage == "report")
    need_pose_export = not poses and (need_dock or (bool(vina) and not systems))
    need_build = not systems and args.stage in {"full", "build"}
    produce = args.stage == "full"
    need_gmx = bool(need_build or produce or external_prod)
    if need_gmx and not gmxrc.is_file():
        raise ValueError(f"Missing CPU/report GMXRC: {gmxrc}")
    if produce and not md_gmxrc.is_file():
        raise ValueError(f"Missing production GMXRC: {md_gmxrc}")
    if need_dock or need_pose_export:
        required = ["mk_export.py"] if need_pose_export else []
        if need_dock:
            required += ["mk_prepare_receptor.py", "mk_prepare_ligand.py", "vina"]
    else:
        required = []
    if need_build:
        required += ["antechamber", "parmchk2", "tleap", "obabel"]
    missing = [exe for exe in required if not os.access(env / "bin" / exe, os.X_OK)]
    if missing:
        raise ValueError(f"Missing executables in mdprep: {', '.join(missing)}")
    mods = ["numpy", "matplotlib", "reportlab", "pymol2"]
    if need_dock:
        mods += ["pdbfixer", "openmm", "meeko"]
    if need_pose_export:
        mods += ["rdkit"]
    if need_build or external_prod:
        mods += [name for name in ("parmed", "rdkit") if name not in mods]
    pairs = previous["pairs"] if previous else select_pairs(root, vina, poses, systems)
    replicate = int(os.getenv("MD_REPLICATE", "1"))
    if replicate < 1:
        raise ValueError("MD_REPLICATE must be positive")
    md_seed = args.seed + replicate - 1
    vina_seed = args.vina_seed if args.vina_seed is not None else args.seed
    if max(args.seed, md_seed, vina_seed) > 2147483647:
        raise ValueError("Random seeds must fit a signed 32-bit integer")
    if not pairs or len({r["pair"] for r in pairs}) != len(pairs) or any(
        not SAFE.fullmatch(r[k]) or r[k] in {".", ".."} for r in pairs for k in ("pair", "target", "ligand")
    ):
        raise ValueError("Pair identifiers must be unique and contain only letters, numbers, _, - or .")
    validate_paths(vina, poses, systems, pairs)
    if args.target:
        if not (need_dock or poses):
            raise ValueError("--target requires fresh docking or exported poses")
        pairs = [pair for pair in pairs if pair["target"] == args.target]
        if not pairs:
            raise ValueError(f"Target not found: {args.target}")
        if poses and need_build:
            missing_poses = {pair["pair"] for pair in pairs} - keyed(poses / "selected_poses.csv").keys()
            if missing_poses:
                raise ValueError("Selected poses missing for: " + ", ".join(sorted(missing_poses)))
    if args.ranks and not need_pose_export:
        raise ValueError("--ranks applies when poses are exported from Vina")
    if not (0.002 <= args.ns <= 10000):
        raise ValueError("--ns must be between 0.002 and 10000")
    if not math.isfinite(args.pressure_bar):
        raise ValueError("--pressure-bar must be finite")
    if args.md_padding_a < 10:
        raise ValueError("--md-padding-a must be at least 10 Å")
    vina_cpus = args.vina_cpus or min(4, args.prep_threads)
    em_threads = args.em_threads or min(2, args.prep_threads)
    if (need_dock and vina_cpus > args.prep_threads) or (need_build and em_threads > args.prep_threads):
        raise ValueError("Vina CPUs and EM threads per pair cannot exceed --prep-threads")
    nsteps = count_steps(args.ns * 1000, args.md_dt_ps, "--ns")
    md_settings = dict(
        temperature_k=args.temperature_k, pressure_bar=args.pressure_bar,
        nvt_dt_ps=args.nvt_dt_ps, npt_dt_ps=args.npt_dt_ps, dt_ps=args.md_dt_ps,
        nvt_steps=count_steps(args.nvt_ps, args.nvt_dt_ps, "--nvt-ps"),
        npt_steps=count_steps(args.npt_ps, args.npt_dt_ps, "--npt-ps"),
        trajectory_steps=count_steps(args.trajectory_ps, args.md_dt_ps, "--trajectory-ps"),
    )
    heme = Path(args.heme_dir or root / "md_heme").resolve()
    prior_params = previous.get("component_params_dir") if previous and args.stage == "report" else None
    params = Path(args.component_params_dir or prior_params or root / "md_components").resolve()
    policy_path = Path(args.component_policy or root / "receptor_components.json").resolve()
    templates_dir = Path(args.vina_template_dir or root / "vina_templates").resolve()
    code = Path(__file__).resolve().parent
    if not shutil.which("sbatch"):
        raise ValueError("sbatch not found. Run from a Slurm login node.")
    inventory = []
    if need_dock:
        inventory = inspect_receptors(root, {p["target"] for p in pairs}, read_policy(policy_path),
                                      template_catalog(templates_dir), params, heme)
        for row in inventory:
            if row["action"] in {"keep", "review", "replace_cso_with_cys", "p450_axial_cys"}:
                print(f"[components] {row['target']} {row['component']}:{row['chain']}:{row['residue']} "
                      f"{row['action']} | docking={row['docking_template'] or '–'} | "
                      f"MD={row['md_recipe'] or '–'}", flush=True)
    if args.check:
        preflight(mods, str(conda), str(env))
        print(f"Input check passed: {len(pairs)} pairs. Production: {produce}.")
        return 0
    out_base = root / "data4md"
    out_base.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="md-run-", dir=out_base))
    (run / "slurm").mkdir()
    snapshot = shutil.copytree(code, run / "code", ignore=shutil.ignore_patterns("__pycache__"))
    # GitHub's web upload can store shell scripts without an executable bit.
    gmx_wrapper = snapshot / "gmx_exec.sh"
    gmx_wrapper.chmod(gmx_wrapper.stat().st_mode | 0o100)
    if need_dock:
        shutil.copyfile(policy_path, run / "receptor_components.json")
        template_snapshot = run / "vina_templates"
        template_snapshot.mkdir()
        for template in sorted(templates_dir.glob("*.json")):
            shutil.copyfile(template, template_snapshot / template.name)
        write_csv(run / "component_preflight.csv", INVENTORY_FIELDS, inventory)
    config = dict(
        root=str(root), stage=args.stage, pairs=pairs, env=str(env), conda=str(conda),
        gmxrc=str(gmxrc) if need_gmx else "", md_gmxrc=str(md_gmxrc) if produce else "",
        partition=args.partition,
        md_partition=args.md_partition or ("NV4090" if args.gpu else args.partition),
        gres=args.gres, gpu=args.gpu, ns=args.ns, nsteps=nsteps, md_settings=md_settings,
        md_threads=args.md_threads, md_parallel=args.md_parallel, memory=args.memory,
        prep_time=args.prep_time, md_time=args.md_time or "2-00:00:00", report_time=args.report_time,
        need_dock=need_dock, need_pose_export=need_pose_export, need_build=need_build, produce=produce,
        modules=mods, heme_dir=str(heme), component_params_dir=str(params), target=args.target or "",
        vina_dir=str(vina or run / "vina"), poses_dir=str(poses or run / "poses"),
        systems_dir=str(systems or run / "systems"), external_production=bool(external_prod),
        production_dir=str(external_prod or run / "production"),
        ranks=str(Path(args.ranks).resolve(strict=True)) if args.ranks else "",
        prep_threads=args.prep_threads,
        padding=str(args.md_padding_a), salt=str(args.md_salt_m),
        em_threads=em_threads, em_steps=args.em_steps, em_tolerance=args.em_tolerance,
        seed=args.seed, md_seed=md_seed, vina_cpus=vina_cpus, vina_seed=vina_seed,
        vina_settings={
            "MD_SEED": str(args.seed),
            "VINA_BOX_PADDING_A": str(args.vina_padding_a),
            "VINA_EXHAUSTIVENESS": str(args.vina_exhaustiveness),
            "VINA_NUM_MODES": str(args.vina_num_modes),
            "VINA_ENERGY_RANGE": str(args.vina_energy_range),
        },
        replicate=replicate,
        gmx_modules=os.getenv("MD_GMX_MODULES", ""),
        report_workers=args.report_workers, analysis_max_frames=args.analysis_max_frames,
        report_require_complete=args.report_require_complete,
        mmpbsa_bin=energy_bin, mmpbsa_results_dir=str(energy_dir or ""),
        mmpbsa_status=energy_status, mmpbsa_detail=energy_detail,
        mmpbsa_frames=args.mmpbsa_frames, mmpbsa_start_fraction=args.mmpbsa_start_fraction,
    )
    write_json(run / "config.json", config)
    write_csv(run / "pairs.csv", ("pair", "target", "ligand"), pairs)
    print(f"Run: {run}", flush=True)
    prep = submit(run, config, "prepare", args.prep_threads, args.prep_time, args.partition)
    print(f"prepare: {prep}", flush=True)
    write_json(run / "jobs.json", [("prepare", prep)])
    jobs = submit_remaining(run, config, prep)
    write_json(run / "jobs.json", [("prepare", prep), *jobs])
    return 0


def preflight(modules, conda=None, prefix=None):
    if conda:
        subprocess.run([conda, "run", "-p", prefix, "python", "-c",
                        "import " + ", ".join(modules)], check=True)
        return
    for module in modules:
        importlib.import_module(module)


def require_gmx(run, label):
    logfile = run / "logs" / f"{label}.log"
    logfile.parent.mkdir(exist_ok=True)
    gmx = os.getenv("MD_GMX_BIN", "")
    with logfile.open("w") as log:
        executable = os.getenv("MD_GMX_REAL_BIN") or gmx or "(unavailable)"
        log.write(f"Node: {os.uname().nodename}\nGROMACS: {executable}\n")
        log.write(f"GCC runtime directory: {os.getenv('MD_GMX_GCC_LIB_DIR') or '(default)'}\n")
        log.write(f"Module library path: {os.getenv('MD_GMX_MODULE_LIBRARY_PATH') or '(empty)'}\n")
        log.flush()
        error = os.getenv("MD_GMX_INIT_ERROR")
        if error or not gmx:
            log.write((error or "GMXRC did not provide gmx") + "\n")
        else:
            try:
                proc = subprocess.run([gmx, "--version"], stdout=log, stderr=subprocess.STDOUT)
                if proc.returncode == 0:
                    return gmx
                log.write(f"\nExit status: {proc.returncode}\n")
            except OSError as exc:
                log.write(str(exc) + "\n")
    detail = logfile.read_text(errors="replace").strip().splitlines()
    raise RuntimeError(f"GROMACS startup failed. See {logfile}. " + " | ".join(detail[-8:]))


def stage_status(run, stage, value, detail=""):
    write_json(run / "status" / f"{stage}.json", {"status": value, "detail": detail})


def run_step(run, stage, cmd, env=None):
    logfile = run / "logs" / f"{stage}.log"
    logfile.parent.mkdir(exist_ok=True)
    stage_status(run, stage, "running", str(logfile))
    print(f"[{stage}] {logfile}", flush=True)
    try:
        with logfile.open("w") as log:
            rc = subprocess.run(cmd, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    except OSError as exc:
        stage_status(run, stage, "failed", str(exc))
        return 1
    stage_status(run, stage, "ok" if rc == 0 else "issues", f"exit={rc} {logfile}")
    return rc


def prepare(run, cfg):
    try:
        preflight([name for name in cfg["modules"] if name not in {"matplotlib", "reportlab", "pymol2"}])
        stage_status(run, "preflight", "ok")
    except Exception as exc:
        stage_status(run, "preflight", "failed", str(exc))
        raise
    vina, poses, systems = (Path(cfg[key]) for key in ("vina_dir", "poses_dir", "systems_dir"))
    code = run / "code"
    py = sys.executable
    issues = False
    if cfg["need_dock"]:
        # Keep Slurm output paths job-local so removed inputs cannot leave stale configs.
        environment = os.environ | {
            **cfg["vina_settings"],
            "VINA_DATA_DIR": str(Path(cfg["root"]) / "data"),
            "VINA_OUT_DIR": str(vina),
            "VINA_TARGET": cfg["target"],
            "MD_COMPONENT_POLICY": str(run / "receptor_components.json"),
            "MD_VINA_TEMPLATE_DIR": str(run / "vina_templates"),
            "MD_LOCAL_PARAMS_DIR": cfg["component_params_dir"],
            "MD_LEGACY_HEME_DIR": cfg["heme_dir"],
        }
        issues |= bool(run_step(run, "vina_prepare", [py, str(code / "prepare_vina_inputs.py")], environment))
        if not rows(vina / "vina_manifest.csv"):
            return 1
        cpu = cfg["vina_cpus"]
        issues |= bool(run_step(run, "docking", [
            py, str(code / "run_vina_docking.py"), "--config-dir", str(vina / "conf"),
            "--logs-dir", str(vina / "docking_logs"),
            "--parallel-jobs", str(cfg["prep_threads"] // cpu), "--cpu-per-dock", str(cpu),
            "--seed", str(cfg["vina_seed"]),
        ]))
    elif (vina / "vina_manifest.csv").is_file():
        stage_status(run, "docking", "reused", str(vina))
    if cfg["need_pose_export"]:
        cmd = [py, str(code / "prepare_md_poses.py"), "--vina-dir", str(vina), "--out", str(poses)]
        if cfg["ranks"]:
            cmd += ["--rank-file", cfg["ranks"]]
        issues |= bool(run_step(run, "poses", cmd))
    elif (poses / "selected_poses.csv").is_file():
        stage_status(run, "poses", "reused", str(poses))
    if cfg["need_build"]:
        if not rows(poses / "selected_poses.csv"):
            stage_status(run, "systems", "blocked", "No exported poses")
            return 1
        try:
            gmx = require_gmx(run, "gmx_prepare")
        except RuntimeError as exc:
            stage_status(run, "systems", "blocked", str(exc))
            print(exc, file=sys.stderr, flush=True)
            return 1
        threads = cfg["em_threads"]
        cmd = [
            py, str(code / "build_gromacs_systems.py"), "--poses", str(poses),
            "--out", str(systems), "--heme-dir", cfg["heme_dir"],
            "--component-params-dir", cfg["component_params_dir"],
            "--gmx", gmx,
            "--jobs", str(cfg["prep_threads"] // threads), "--threads", str(threads),
            "--padding", cfg["padding"], "--salt", cfg["salt"],
            "--seed", str(cfg.get("seed", 42)),
            "--em-steps", str(cfg["em_steps"]), "--em-tolerance", str(cfg["em_tolerance"]),
        ]
        if cfg["target"]:
            cmd += ["--target", cfg["target"]]
        issues |= bool(run_step(run, "systems", cmd))
    elif (systems / "system_summary.csv").is_file():
        stage_status(run, "systems", "reused", str(systems))
    return int(issues)


def report(run, cfg):
    report_dir = run / f"visualization-{os.environ['SLURM_JOB_ID']}"
    prod = Path(cfg["production_dir"])
    command = [sys.executable, str(run / "code/visualize_md.py"),
               "--stage-root", str(run), "--vina-dir", cfg["vina_dir"], "--out", str(report_dir),
               "--pair-manifest", str(run / "pairs.csv"),
               "--workers", str(cfg.get("report_workers", 2)),
               "--analysis-max-frames", str(cfg.get("analysis_max_frames", 1000)),
               "--temperature", str(cfg["md_settings"]["temperature_k"]),
               "--salt-m", str(cfg["salt"]),
               "--mmpbsa-frames", str(cfg.get("mmpbsa_frames", 50)),
               "--mmpbsa-start-fraction", str(cfg.get("mmpbsa_start_fraction", .5))]
    for key in ("mmpbsa_bin", "mmpbsa_results_dir", "mmpbsa_status", "mmpbsa_detail", "component_params_dir"):
        if cfg.get(key):
            command += ["--" + key.replace("_", "-"), cfg[key]]
    for key, option, marker in (
        ("poses_dir", "--pose-dir", "selected_poses.csv"),
        ("systems_dir", "--system-dir", "system_summary.csv"),
    ):
        if (Path(cfg[key]) / marker).is_file():
            command += [option, cfg[key]]
        elif key == "systems_dir":
            command.append("--no-system-results")
    if prod.is_dir() or cfg["produce"]:
        command += ["--prod-dir", str(prod)]
        if not cfg["external_production"] or cfg.get("report_require_complete"):
            command.append("--require-complete-md")
    rc = run_step(run, "reports", command)
    from audit_run import audit
    problems = audit(run, cfg, report_dir)
    print(f"PDFs: {report_dir / 'pdf'}\nAudit: {report_dir / 'workflow_audit.csv'}", flush=True)
    return int(bool(rc or problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    ap = sub.add_parser("launch")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--stage", choices=("full", "build", "dock", "report"), default="full")
    for option in ("vina-dir", "poses-dir", "systems-dir", "production-dir", "heme-dir", "ranks", "component-policy", "vina-template-dir", "component-params-dir"):
        ap.add_argument(f"--{option}", type=Path)
    ap.add_argument("--target", help="Select one target by PDB filename stem, including when reusing exported poses")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--reuse-docking-from", type=Path, help="Reuse Vina and selected poses from a prior run directory")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--ns", type=float, default=40)
    ap.add_argument("--partition", default="batch")
    ap.add_argument("--md-partition")
    ap.add_argument("--gres", default="gpu:1")
    ap.add_argument("--prep-threads", type=positive, default=8)
    ap.add_argument("--md-threads", type=positive, default=4)
    ap.add_argument("--md-parallel", type=positive, default=4)
    ap.add_argument("--memory", default="16G")
    ap.add_argument("--prep-time", default="1-00:00:00")
    ap.add_argument("--md-time", help="Wall time per MD pair (default 2 days); may be extended on resume")
    ap.add_argument("--report-time", default="08:00:00")
    ap.add_argument("--report-workers", type=positive, default=int(os.getenv("MD_REPORT_WORKERS", "2")))
    ap.add_argument("--analysis-max-frames", type=positive, default=int(os.getenv("MD_ANALYSIS_MAX_FRAMES", "1000")))
    ap.add_argument("--report-require-complete", action="store_true", help="Require completion markers for imported production")
    ap.add_argument("--mmpbsa-bin", default=os.getenv("MD_MMPBSA_BIN"))
    ap.add_argument("--mmpbsa-results-dir", default=os.getenv("MD_MMPBSA_RESULTS_DIR", ""))
    ap.add_argument("--mmpbsa-frames", type=positive, default=int(os.getenv("MD_MMPBSA_FRAMES", "50")))
    ap.add_argument("--mmpbsa-start-fraction", type=nonnegative_real,
                    default=os.getenv("MD_MMPBSA_START_FRACTION", "0.5"))
    ap.add_argument("--vina-padding-a", type=nonnegative_real, default=os.getenv("VINA_BOX_PADDING_A", "12"))
    ap.add_argument("--vina-exhaustiveness", type=positive, default=os.getenv("VINA_EXHAUSTIVENESS", "1024"))
    ap.add_argument("--vina-num-modes", type=positive, default=os.getenv("VINA_NUM_MODES", "40"))
    ap.add_argument("--vina-energy-range", type=positive_real, default=os.getenv("VINA_ENERGY_RANGE", "8"))
    ap.add_argument("--vina-cpus", type=positive)
    ap.add_argument("--seed", type=positive, default=os.getenv("MD_SEED", "42"))
    ap.add_argument("--vina-seed", type=positive, default=os.getenv("VINA_SEED") or None)
    ap.add_argument("--md-padding-a", type=positive_real, default=os.getenv("MD_BOX_PADDING_A", "12"))
    ap.add_argument("--md-salt-m", type=nonnegative_real, default=os.getenv("MD_SALT_M", "0.15"))
    ap.add_argument("--em-threads", type=positive)
    ap.add_argument("--em-steps", type=positive, default=50000)
    ap.add_argument("--em-tolerance", type=positive_real, default=1000)
    ap.add_argument("--temperature-k", type=positive_real, default=300)
    ap.add_argument("--pressure-bar", type=float, default=1)
    ap.add_argument("--nvt-ps", type=positive_real, default=100)
    ap.add_argument("--npt-ps", type=positive_real, default=200)
    ap.add_argument("--nvt-dt-ps", type=positive_real, default=0.001)
    ap.add_argument("--npt-dt-ps", type=positive_real, default=0.002)
    ap.add_argument("--md-dt-ps", type=positive_real, default=0.002)
    ap.add_argument("--trajectory-ps", type=positive_real, default=5)
    for name in ("prepare", "production", "report"):
        sub.add_parser(name).add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.phase == "launch":
            return launch(args)
        run = args.run
        cfg = json.loads((run / "config.json").read_text())
        if args.phase == "prepare":
            return prepare(run, cfg)
        if args.phase == "production":
            from production_md import production
            return production(run, cfg, int(os.environ["SLURM_ARRAY_TASK_ID"]))
        return report(run, cfg)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"[{args.phase}] {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
