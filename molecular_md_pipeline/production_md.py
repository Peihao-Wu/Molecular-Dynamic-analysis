"""Run NVT, NPT and production MD for one pair in a Slurm array."""
from __future__ import annotations

import fcntl
import hashlib
import os
import re
import subprocess
from pathlib import Path

from workflow import keyed, require_gmx, write_json

COMMON = """integrator = md
cutoff-scheme = Verlet
nstlist = 20
coulombtype = PME
rcoulomb = 1.0
vdwtype = Cut-off
rvdw = 1.0
DispCorr = EnerPres
pbc = xyz
constraints = h-bonds
constraint-algorithm = lincs
tcoupl = V-rescale
tc-grps = System
tau-t = 1.0
ref-t = {temperature}
comm-mode = Linear
nstcomm = 100
nstcalcenergy = 100
nstenergy = 500
nstlog = 500
nstxout = 0
nstvout = 0
nstfout = 0
"""
PRESSURE = """pcoupl = C-rescale
pcoupltype = isotropic
tau-p = 5
ref-p = {pressure}
compressibility = 4.5e-5
"""
CHECKPOINT_STEP = re.compile(r"^\s*step\s*[:=]\s*(\d+)\s*$", re.I | re.M)


def gmx_job(gmx, args, folder, log, selection="", *, env=None):
    with (folder / log).open("a") as handle:
        handle.write("\n" + " ".join(args) + "\n")
        handle.flush()
        rc = subprocess.run([gmx, *args], cwd=folder, input=selection, text=True,
                            stdout=handle, stderr=subprocess.STDOUT, env=env).returncode
    if rc:
        raise RuntimeError(f"{args[0]} exit {rc}. See {folder / log}")


def checkpoint_step(gmx, folder, name):
    path = folder / f"{name}.cpt"
    if not path.is_file():
        return None
    proc = subprocess.run([gmx, "dump", "-cp", path.name], cwd=folder,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    match = CHECKPOINT_STEP.search(proc.stdout)
    if proc.returncode or not match:
        (folder / f"{name}.checkpoint.log").write_text(proc.stdout)
        raise RuntimeError(f"Cannot read checkpoint step. See {folder}/{name}.checkpoint.log")
    return int(match.group(1))


def run_md_phase(gmx, work, name, mdp, nsteps, inputs, cfg):
    tpr = work / f"{name}.tpr"
    cpt = work / f"{name}.cpt"
    gro = work / f"{name}.gro"
    if (step := checkpoint_step(gmx, work, name)) is not None and step >= nsteps and gro.is_file():
        return step
    mdp_file = work / f"{name}.mdp"
    if tpr.exists():
        if not mdp_file.is_file() or mdp_file.read_text() != mdp:
            raise ValueError(f"Existing {name}.tpr disagrees with requested parameters")
        if not cpt.is_file() and any((work / f"{name}.{ext}").exists() for ext in ("log", "edr", "xtc", "gro")):
            # Preserve interrupted files while restarting from the existing TPR.
            from time import time_ns
            archive = work / f"{name}-before-checkpoint-{time_ns()}"
            archive.mkdir()
            for ext in ("log", "edr", "xtc", "gro", "trr"):
                path = work / f"{name}.{ext}"
                if path.exists():
                    path.rename(archive / path.name)
    else:
        mdp_file.write_text(mdp)
        gmx_job(gmx, ["grompp", "-f", mdp_file.name, *inputs, "-o", tpr.name,
                      "-po", f"{name}.processed.mdp"], work, f"{name}.grompp.log")
    args = ["mdrun", "-deffnm", name, "-ntmpi", "1", "-ntomp", str(cfg["md_threads"]),
            "-cpt", "5", "-nb", "gpu" if cfg["gpu"] else "cpu", "-pme", "cpu"]
    if cpt.is_file():
        args += ["-cpi", cpt.name, "-append"]
    gmx_job(gmx, args, work, f"{name}.runner.log", env=os.environ | {"OMP_NUM_THREADS": str(cfg["md_threads"])})
    step = checkpoint_step(gmx, work, name)
    if step is None or step < nsteps or not gro.is_file():
        raise RuntimeError(f"{name} did not complete: checkpoint step {step}/{nsteps}")
    return step


def production(run, cfg, index):
    pair = cfg["pairs"][index]["pair"]
    state_path = run / "status" / "production" / f"{pair}.json"
    systems = Path(cfg["systems_dir"])
    build = keyed(systems / "system_summary.csv").get(pair, {})
    if build.get("status") != "em_converged":
        write_json(state_path, {"status": "blocked", "phase": "EM",
                                "detail": build.get("status", "No system summary for pair")})
        return 1
    try:
        gmx = require_gmx(run, f"gmx_production_{pair}")
    except RuntimeError as exc:
        write_json(state_path, {"status": "failed", "phase": "preflight", "detail": str(exc)})
        print(exc, flush=True)
        return 1
    work = Path(cfg["production_dir"]) / pair
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"{pair}: already running", flush=True)
            return 1
        phase = "input"
        try:
            source = systems / pair
            for file in ("em.gro", "topol.top"):
                if not (source / file).is_file():
                    raise FileNotFoundError(source / file)
            coords = str(source / "em.gro")
            topology = str(source / "topol.top")
            if "md_seed" in cfg:
                seed = cfg["md_seed"]
                nvt_seed = npt_seed = production_seed = seed
            else:
                seed_key = f"{pair}:{cfg.get('replicate', 1)}".encode()
                seed = int(hashlib.sha256(seed_key).hexdigest()[:7], 16) + 1
                nvt_seed, npt_seed, production_seed = seed + 1, seed + 2, seed + 3
            settings = cfg["md_settings"]
            temperature = settings["temperature_k"]
            common = COMMON.format(temperature=temperature)
            constant_pressure = common + PRESSURE.format(pressure=settings["pressure_bar"])
            nvt_steps, npt_steps, md_steps = settings["nvt_steps"], settings["npt_steps"], cfg["nsteps"]
            trajectory_steps = min(settings["trajectory_steps"], md_steps)
            nvt = (common + f"dt = {settings['nvt_dt_ps']}\nnsteps = {nvt_steps}\ncontinuation = no\n"
                   f"gen-vel = yes\ngen-temp = {temperature}\ngen-seed = {seed}\nld-seed = {nvt_seed}\npcoupl = no\n")
            npt = (constant_pressure + f"dt = {settings['npt_dt_ps']}\nnsteps = {npt_steps}\n"
                   f"continuation = yes\ngen-vel = no\nld-seed = {npt_seed}\n")
            md = (constant_pressure + f"dt = {settings['dt_ps']}\nnsteps = {md_steps}\ncontinuation = yes\n"
                  f"gen-vel = no\nld-seed = {production_seed}\n"
                  f"nstxout-compressed = {trajectory_steps}\ncompressed-x-grps = System\n")
            for phase, phase_mdp, total, initial, restart in (
                ("nvt", nvt, nvt_steps, coords, None),
                ("npt", npt, npt_steps, "nvt.gro", "nvt.cpt"),
                ("md", md, md_steps, "npt.gro", "npt.cpt"),
            ):
                write_json(state_path, {"status": "running", "phase": phase, "detail": str(work)})
                inputs = ["-c", initial, "-p", topology]
                if restart:
                    inputs += ["-t", restart]
                step = run_md_phase(gmx, work, phase, phase_mdp, total, inputs, cfg)
            if not (work / "md.xtc").is_file() or (work / "md.xtc").stat().st_size == 0:
                raise RuntimeError("Production XTC missing or empty")
            write_json(work / "md_complete.json", {"step": step, "ns": cfg["ns"], "seed": seed})
            write_json(state_path, {"status": "complete", "phase": "md", "detail": str(work)})
            print(f"{pair}: production complete ({cfg['ns']:g} ns)", flush=True)
            return 0
        except (OSError, ValueError, RuntimeError) as exc:
            (work / "md_complete.json").unlink(missing_ok=True)
            write_json(state_path, {"status": "failed", "phase": phase, "detail": str(exc)})
            print(f"{pair}: {phase}: {exc}", flush=True)
            return 1
