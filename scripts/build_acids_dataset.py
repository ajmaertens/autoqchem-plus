"""Build the 100-carboxylic-acid dataset through three descriptor workflows.

Composite level-of-theory: an MLIP (eSEN-sm) provides the geometry (RDKit-generated
conformer ensemble, each MLIP-optimized) and a cheaper-or-DFT single point provides
the descriptors -- the SP//opt idea with the MLIP in the opt slot.

  * xtb_mlip   GFN2-xTB // eSEN-sm                              (fast, xtb electronic)
  * dft_mlip   wB97-XD/def2-TZVPP/SMD(DCM) // eSEN-sm           (ORCA SP on MLIP geom)
  * orca_crest wB97-XD/def2-TZVPP/SMD(DCM) // wB97-XD/def2-SVP  (full ORCA DFT, CREST)

Staged + resumable: every (molecule, stage) result is checkpointed so a long
campaign survives interruptions. Stage `geom` runs locally (MLIP); the SP/DFT
stages submit to Hoffman2 (SGE) in batches (submit-all -> poll_many -> fetch).

    PYTHONPATH=src python scripts/build_acids_dataset.py --stage geom --limit 100
    AQP_HOFFMAN2_HOST=hoffman2 ... --stage xtb_mlip --limit 100
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ACIDS = "scripts/carboxylic_acids_100.json"
GEOM_CACHE = "scripts/_acids_geometries.json"
RESULTS = "scripts/_acids_results.json"
MLIP_MODEL = "esen-sm"

SCRATCH_BASE = "/u/scratch/m/maertens/aqp_acids"
ORCA_BIN = "/u/local/apps/orca/6.0.0/openmpi-4.1.6/orca"
CREST_BIN = "/u/home/m/maertens/bin/crest/crest"
MODULE_MAP = {"xtb": "xtb/6.4.1", "orca": "orca/6.0.0", "crest": "xtb/6.4.1"}

LEVELS = {"xtb_mlip": "GFN2-xTB//eSEN-sm",
          "dft_mlip": "wB97-XD/def2-TZVPP/SMD(DCM)//eSEN-sm",
          "orca_crest": "wB97-XD/def2-TZVPP/SMD(DCM)//wB97-XD/def2-SVP"}


def _load(path, default):
    return json.load(open(path)) if os.path.isfile(path) else default


def _save(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def _checkpoint(key, value):
    r = _load(RESULTS, {})
    r[key] = value
    _save(RESULTS, r)


def _write_live(label, done, running, queued, cores, detail=None):
    """Publish a live cluster-activity snapshot the demo app can poll (bridge so a
    long standalone campaign shows up in the web UI). ``detail`` is an optional
    per-molecule row list (capped) for the monitor table. No-op unless
    AQP_CAMPAIGN_LIVE names a file."""
    path = os.environ.get("AQP_CAMPAIGN_LIVE")
    if not path:
        return
    import datetime
    try:
        _save(path, {"stage": label, "done": done, "running": running, "queued": queued,
                     "cores": cores, "detail": (detail or [])[:500],
                     "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat()})
    except Exception:
        pass


# --- failure diagnosis + phase/error-tailored retry -----------------------------
def classify_failure(phase, out_dir):
    """Read a failed job's output and name *why* it failed, so the retry can be
    tailored. Different phases fail differently; so do different errors within a
    phase. Returns: oom | walltime | imaginary_freq | scf_nonconv | crest_error |
    orca_error | unknown."""
    import re

    def read(name):
        p = os.path.join(out_dir or "", name)
        return open(p, errors="ignore").read() if os.path.isfile(p) else ""

    status = read("STATUS")
    m = re.search(r"EXIT_CODE=(-?\d+)", status)
    exit_code = int(m.group(1)) if m else None

    if phase == "crest":
        log = read("engine_stdout.txt")
        if re.search(r"ABNORMAL|\[ERROR\]|fatal", log, re.I):
            return "crest_error"
        return "walltime"                                  # hung/killed CREST -> more time / faster method
    if phase in ("mlip",):
        return "mlip_nonconv" if re.search(r"not converge|failed", read("engine_stdout.txt"), re.I) else "unknown"

    # DFT (orca / orca_crest) and xtb single points
    log = read("job.out") + read("main.out") + read("nmr.out") + read("engine_stdout.txt")
    if re.search(r"imaginary (mode|frequenc)|\*+\s*\d*\s*imaginary", log, re.I):
        return "imaginary_freq"
    if re.search(r"SCF NOT CONVERGED|SCF *failed to converge|wavefunction.*not.*converg", log, re.I):
        return "scf_nonconv"
    if not status.strip():                                 # no sentinel -> the scheduler killed it
        return "oom"                                       # OOM is the usual killer here (walltime escalates next)
    if exit_code in (137, 152):
        return "walltime"
    if re.search(r"ORCA finished by error|aborting the run|insufficient", log, re.I):
        return "orca_error"
    return "unknown"


#: per-(phase, failure) escalation ladders -- indexed by retry attempt (0,1,2)
def retry_remedy(phase, kind, attempt):
    """Tailored fix for a (phase, failure kind) at a given retry attempt, or None to
    give up. ``resources`` override the SGE request (mem/walltime); ``opts`` change
    the engine input (e.g. tighter opt, SCF aids). Escalates each attempt."""
    i = min(attempt, 2)
    dft_mem = ["32G", "48G", "64G"][i]
    if kind == "oom":
        mem = {"crest": ["8G", "16G", "24G"], "xtb": ["8G", "16G", "24G"]}.get(phase, ["32G", "48G", "64G"])[i]
        r = {"mem": mem}
        if attempt >= 1:                                   # 2nd try: it might be walltime not memory
            r["walltime"] = "48:00:00" if phase != "crest" else "16:00:00"
        return {"resources": r, "note": f"OOM/killed → mem {mem}" + (" + walltime" if attempt >= 1 else "")}
    if kind == "walltime":
        wt = {"crest": ["16:00:00", "24:00:00", "24:00:00"], "xtb": ["04:00:00", "08:00:00", "08:00:00"]}\
            .get(phase, ["48:00:00", "72:00:00", "96:00:00"])[i]
        r = {"walltime": wt}
        if phase == "crest" and attempt >= 1:              # a hung CREST -> switch to the faster GFN-FF
            return {"resources": r, "opts": {"gfn": "ff"}, "note": f"CREST hang → GFN-FF + walltime {wt}"}
        return {"resources": r, "note": f"walltime → {wt}"}
    if kind == "imaginary_freq":                           # geometry not a true minimum -> tighten the opt
        kw = ["TightOpt", "VeryTightOpt", "VeryTightOpt"][i]
        return {"opts": {"extra": kw}, "resources": {"mem": dft_mem},
                "note": f"imaginary frequency → {kw} (re-optimize)"}
    if kind == "scf_nonconv":                              # SCF didn't converge -> robust SCF
        kw = ["SlowConv", "VerySlowConv", "VerySlowConv"][i]
        return {"opts": {"extra": kw}, "note": f"SCF non-convergence → {kw}"}
    if kind == "crest_error":
        return {"opts": {"gfn": "ff"}, "resources": {"walltime": "16:00:00"},
                "note": "CREST error → GFN-FF"}
    if kind == "mlip_nonconv":
        return {"note": "MLIP non-convergence → retry"} if attempt < 2 else None
    # unknown: escalate resources broadly, then give up
    return ({"resources": {"mem": dft_mem, "walltime": "48:00:00"}, "note": "unknown → +resources"}
            if attempt < 2 else None)


def campaign_retry(task, res):
    """run_batch retry hook: diagnose a failed job by its phase, return the tailored
    remedy (or None to give up). Phase = the task's kind (crest/dft) or its engine."""
    phase = task.get("kind") or getattr(task.get("engine"), "name", "")
    if phase == "orca":
        phase = "dft"
    kind = classify_failure(phase, res.output_dir or task.get("wd"))
    remedy = retry_remedy(phase, kind, task.get("_retries", 0))
    if remedy:
        remedy["kind"] = kind
    return remedy


# --- stage geom: RDKit ensemble -> MLIP-opt each (local) ------------------------
def mlip_geometry(smiles, work, n_conf, model=MLIP_MODEL):
    from autoqchem_plus.engines import run_engine
    from autoqchem_plus.engines.inputs import generate_conformers
    from autoqchem_plus.engines.mlip import MLIPEngine
    from autoqchem_plus.execute import LocalExecutor

    ens = generate_conformers(smiles, n_conformers=n_conf, name="c")
    eng, ex = MLIPEngine(model=model), LocalExecutor()
    opt = []
    for i, (xyz_text, _) in enumerate(ens):
        cdir = os.path.join(work, f"conf{i}")
        os.makedirs(cdir, exist_ok=True)
        p = os.path.join(cdir, "in.xyz")
        open(p, "w").write(xyz_text)
        out = run_engine(eng, p, cdir, ex, optimize=True, charge=0, spin=1)
        if out.status.value == "done" and out.geometry_path and os.path.isfile(out.geometry_path):
            opt.append({"energy_h": out.energy_h, "xyz": open(out.geometry_path).read()})
    opt.sort(key=lambda c: c["energy_h"] if c["energy_h"] is not None else 1e9)
    return opt


def stage_geom(mols, limit, n_conf, work):
    cache = _load(GEOM_CACHE, {})
    for i, m in enumerate(mols[:limit]):
        smi = m["canonical_smiles"]
        if cache.get(smi, {}).get("conformers"):
            continue
        try:
            confs = mlip_geometry(smi, os.path.join(work, f"{i:03d}"), n_conf)
            cache[smi] = {"model": MLIP_MODEL, "n_conf": len(confs), "conformers": confs}
            e = confs[0]["energy_h"] if confs else None
            print(f"[{i+1}/{min(limit,len(mols))}] {smi:32s} {len(confs)} conf"
                  + (f"  E={e:.5f} Eh" if e is not None else "  (failed)"))
        except Exception as exc:
            cache[smi] = {"conformers": [], "error": str(exc)}
            print(f"[{i+1}] {smi}  ERROR {exc}")
        _save(GEOM_CACHE, cache)
    print(f"geom: {sum(1 for v in cache.values() if v.get('conformers'))} molecules ready")


# --- cluster helpers ------------------------------------------------------------
def _sge(walltime="06:00:00", mem="8G"):
    from autoqchem_plus.execute.remote import SGEExecutor, SSHRemote
    remote = SSHRemote(os.environ.get("AQP_HOFFMAN2_HOST", "hoffman2"))
    return SGEExecutor(remote, SCRATCH_BASE, module_map=MODULE_MAP, walltime=walltime, mem=mem)


def _descriptors(engine, out_dir):
    from autoqchem_plus.featurize import extract
    if getattr(engine, "name", None) == "xtb":     # xtb: multi-file parse (stdout + charges)
        from autoqchem_plus.featurize.xtb_log import descriptors_from_xtb
        return descriptors_from_xtb(out_dir)
    log = getattr(engine, "descriptor_log", None)
    if not log:
        return []
    path = os.path.join(out_dir, log)
    if not os.path.isfile(path):
        return []
    import logging
    logging.getLogger("cclib").setLevel(logging.CRITICAL)
    try:
        return [{**d.to_row(), "units": d.units} for d in extract(path).descriptors]
    except Exception:
        return []


def run_batch(tasks, executor, poll_s=20, max_cores=None, io_workers=None, on_complete=None,
              label="batch", detail_fn=None, retry_fn=None, max_retries=3):
    """Continuous rolling-window submitter with **parallel submit + fetch** and
    optional **pipelining**.

    Keeps the cluster filled up to a core budget and lets SGE queue the rest -- no
    chunk barrier. The slow, per-job SSH work (staging inputs on submit, SCP-ing
    results back on completion) runs in a bounded thread pool instead of serially,
    so the window fills in seconds and completions drain in parallel -- the throughput
    lever for thousand-molecule campaigns. Cluster state is still one ``qstat`` per
    poll (poll_many). Budget via ``AQP_MAX_CORES`` (default 400); I/O concurrency via
    ``AQP_IO_WORKERS`` (default 12).

    ``on_complete(task, out, res) -> [new tasks]`` lets a finished job enqueue its
    dependents immediately (e.g. a molecule's DFT jobs the moment its CREST search
    lands), so dependent work starts as soon as it's ready instead of waiting for a
    whole stage -- no CREST->DFT barrier, the cluster stays saturated with the mix.

    tasks: [{id, engine, xyz, wd, opts}]. Returns {id: (EngineOutput, JobResult, task)}."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    from autoqchem_plus.execute import JobStatus
    if max_cores is None:
        max_cores = int(os.environ.get("AQP_MAX_CORES", "400"))
    if io_workers is None:
        io_workers = int(os.environ.get("AQP_IO_WORKERS", "12"))

    pending = deque(tasks)
    inflight = {}                    # handle -> (task, cores)
    committed = 0                    # cluster cores held by inflight + in-progress submits
    results = {}
    pool = ThreadPoolExecutor(max_workers=io_workers)
    submitting = {}                  # future -> (task, cores)
    fetching = set()                 # futures returning (id, out, res, task)
    last_poll = 0.0

    def _do_submit(spec):
        return executor.submit(spec)                       # SSH staging + qsub (slow)

    def _do_fetch(h, task):
        res = executor.result(h, local_dir=os.path.join(task["wd"], "out"))  # SCP back
        out = task["engine"].parse(res, res.output_dir or task["wd"])
        return task["id"], out, res, task

    while pending or inflight or submitting or fetching:
        # dispatch submissions up to the core budget (parallel staging)
        while pending:
            t = pending[0]
            spec = t.get("_spec") or t["engine"].build_jobspec(t["xyz"], t["wd"], **t.get("opts", {}))
            if t.get("_resources"):                        # retry: escalate mem/walltime
                import dataclasses
                spec = dataclasses.replace(spec, resources={**spec.resources, **t["_resources"]})
            c = int(spec.resources.get("pe_shared") or 1)
            if (inflight or submitting) and committed + c > max_cores:
                t["_spec"] = spec
                break
            fut = pool.submit(_do_submit, spec)
            submitting[fut] = (t, c)
            committed += c
            t.pop("_spec", None)
            pending.popleft()
        # reap finished submissions -> inflight
        for fut in [f for f in submitting if f.done()]:
            t, c = submitting.pop(fut)
            try:
                inflight[fut.result()] = (t, c)
            except Exception as exc:                       # transient SSH failure -> requeue once
                committed -= c
                if t.get("_tries", 0) < 2:
                    t["_tries"] = t.get("_tries", 0) + 1
                    pending.append(t)
                else:
                    print(f"    ! submit gave up on {t['id']}: {exc}", flush=True)
        # poll cluster state once per interval (single qstat)
        now = time.time()
        if inflight and now - last_poll >= poll_s:
            last_poll = now
            states = executor.poll_many(list(inflight.keys()))
            for h in [h for h, st in states.items() if st in (JobStatus.DONE, JobStatus.FAILED)]:
                t, c = inflight.pop(h)
                committed -= c                             # cluster cores freed on completion
                fetching.add(pool.submit(_do_fetch, h, t))
            detail = None
            if detail_fn:
                try:
                    detail = detail_fn([t for t, _ in inflight.values()], list(pending), results)
                except Exception:
                    detail = None
            _write_live(label, len(results), len(inflight), len(pending) + len(submitting),
                        committed, detail)
        # reap finished fetches -> results (with tailored retry, + dependents)
        for fut in [f for f in fetching if f.done()]:
            fetching.discard(fut)
            try:
                tid, out, res, t = fut.result()
                # a failed job gets a diagnosed, phase-tailored retry before it counts
                if res.status.value == "failed" and retry_fn and t.get("_retries", 0) < max_retries:
                    remedy = retry_fn(t, res)
                    if remedy:
                        t["_retries"] = t.get("_retries", 0) + 1
                        if remedy.get("resources"):
                            t["_resources"] = {**t.get("_resources", {}), **remedy["resources"]}
                        if remedy.get("opts"):
                            t["opts"] = {**t.get("opts", {}), **remedy["opts"]}
                        t.pop("_spec", None)               # force a rebuild with the new opts
                        print(f"    ↻ retry {tid} ({t['_retries']}/{max_retries}): "
                              f"{remedy.get('kind','?')} → {remedy.get('note','')}", flush=True)
                        pending.append(t)
                        continue                           # not final; don't record or fire on_complete
                results[tid] = (out, res, t)
                if on_complete:
                    followups = on_complete(t, out, res)
                    if followups:
                        pending.extend(followups)
                if len(results) % 10 == 0:
                    print(f"    {len(results)} done · {len(inflight)} running "
                          f"(~{committed} cores) · {len(pending)+len(submitting)} queued", flush=True)
            except Exception as exc:
                print(f"    ! fetch failed: {exc}", flush=True)
        time.sleep(0.5)
    pool.shutdown(wait=True)
    return results


# --- SP-on-MLIP-geometry stages (xtb_mlip, dft_mlip) ----------------------------
def _sp_engine(kind):
    from autoqchem_plus.engines.orca import ORCAEngine
    from autoqchem_plus.engines.xtb import XTBEngine
    if kind == "xtb_mlip":
        return XTBEngine(), {}, "xtb"
    return ORCAEngine(binary=ORCA_BIN, sp_properties=True), {}, "orca"


def stage_sp_on_mlip(mols, limit, work, kind):
    """One SP per MLIP-optimized conformer, then aggregate the descriptors over the
    ensemble into min/max/Boltzmann/lowest-energy variants (weighted by the SP
    energies) -- the auto-qchem workflow with the MLIP providing the geometry set."""
    from autoqchem_plus.featurize.aggregate import aggregate_descriptors_multi

    geoms = _load(GEOM_CACHE, {})
    results = _load(RESULTS, {})
    engine, opts, ename = _sp_engine(kind)
    tasks, by_mol = [], {}
    for i, m in enumerate(mols[:limit]):
        smi = m["canonical_smiles"]
        if results.get(f"{smi}|{kind}", {}).get("status") == "done":
            continue
        g = geoms.get(smi)
        if not g or not g.get("conformers"):
            print(f"  skip {smi}: no MLIP geometry")
            continue
        by_mol[smi] = []
        for j, conf in enumerate(g["conformers"]):          # one SP per conformer
            wd = os.path.join(work, f"{kind}_{i:03d}_c{j}")
            os.makedirs(wd, exist_ok=True)
            xyz = os.path.join(wd, "geom.xyz")
            open(xyz, "w").write(conf["xyz"])
            tid = f"{smi}##{j}"
            tasks.append({"id": tid, "engine": engine, "xyz": xyz, "wd": wd, "opts": opts,
                          "smi": smi, "conf_xyz": conf["xyz"]})
            by_mol[smi].append(tid)
    print(f"{kind}: {len(tasks)} SPs across {len(by_mol)} molecules")
    if not tasks:
        return
    # DFT SP (def2-TZVPP + GIAO NMR, esp. on halogens) needs more memory/walltime
    executor = _sge(walltime="12:00:00", mem="16G") if kind == "dft_mlip" else _sge()

    phase = "DFT" if kind == "dft_mlip" else "xTB"        # SP tier (geometry is the MLIP)

    def detail_fn(inflight_tasks, pending_tasks, results):
        """Per-molecule status for the live monitor: SP progress over the molecule's
        MLIP conformer ensemble (single phase -- no CREST search here)."""
        pend = {t["id"] for t in pending_tasks}
        run = {t["id"] for t in inflight_tasks}
        rows = []
        for smi, tids in by_mol.items():
            d = sum(1 for t in tids if t in results and results[t][1].status.value == "done")
            bad = sum(1 for t in tids if t in results and results[t][1].status.value != "done")
            n = len(tids)
            if d + bad >= n:                              # all conformers terminal
                st = "done" if d else "failed"            # done if >=1 succeeded (it aggregates)
            elif any(t in run for t in tids):
                st = "running"
            else:
                st = "queued"
            rows.append({"smiles": smi, "phase": phase, "status": st, "detail": f"{d}/{n} conf"})
        return rows

    out = run_batch(tasks, executor, detail_fn=detail_fn, retry_fn=campaign_retry,
                    label=f"{kind} · {LEVELS[kind]}")

    for smi, tids in by_mol.items():
        per_conf_rows, energies, conformers = [], [], []
        for tid in tids:
            if tid not in out:
                continue
            eo, res, t = out[tid]
            if res.status.value != "done" or eo.energy_h is None:
                continue
            per_conf_rows.append(_descriptors(engine, res.output_dir))
            energies.append(eo.energy_h)
            conformers.append({"energy_h": eo.energy_h, "xyz": t["conf_xyz"]})
        if not conformers:
            _checkpoint(f"{smi}|{kind}", {"engine": ename, "workflow": kind, "status": "failed"})
            continue
        # aggregate descriptors over the ensemble (min/max/Boltzmann/lowest-E);
        # sort conformers by energy
        order = sorted(range(len(conformers)), key=lambda k: energies[k])
        conformers = [conformers[k] for k in order]
        descs = aggregate_descriptors_multi([per_conf_rows[k] for k in order],
                                            [energies[k] for k in order])
        _checkpoint(f"{smi}|{kind}", {
            "engine": ename, "workflow": kind, "status": "done",
            "level_of_theory": LEVELS[kind], "conformer_source": "rdkit",
            "mlip_model": MLIP_MODEL, "n_conformers": len(conformers),
            "energy_h": conformers[0]["energy_h"], "descriptors": descs,
            "conformers": conformers})
    print(f"{kind}: done ({sum(1 for s in by_mol if _load(RESULTS,{}).get(f'{s}|{kind}',{}).get('status')=='done')} ok)")


# --- orca_crest: CREST conformers -> full ORCA DFT on EACH -----------------------
HART_PER_KCAL = 627.5094740631

def _select_crest_conformers(ensemble_path, max_conf, window_kcal):
    from autoqchem_plus.engines.inputs import parse_xyz_conformers
    confs = parse_xyz_conformers(ensemble_path) if ensemble_path else []
    confs.sort(key=lambda c: c.get("energy_h") if c.get("energy_h") is not None else 0.0)
    if not confs:
        return []
    emin = confs[0].get("energy_h")
    sel = []
    for c in confs:
        e = c.get("energy_h")
        if emin is not None and e is not None and (e - emin) * HART_PER_KCAL > window_kcal:
            break                                          # sorted -> the rest are higher
        sel.append(c)
        if len(sel) >= max_conf:
            break
    return sel


def stage_orca_crest(mols, limit, work, max_conf=10, window_kcal=3.0):
    """CREST conformer search PIPELINED into full chained ORCA DFT on **every**
    Boltzmann-relevant conformer (within ``window_kcal`` of the lowest, capped at
    ``max_conf``), aggregated min/max/Boltzmann/lowest-E.

    There is no CREST->DFT barrier: the moment a molecule's CREST search lands, its
    DFT jobs are enqueued (via run_batch's on_complete hook) and start running while
    other molecules are still searching -- so DFT capacity is never idle waiting on
    CREST stragglers, and the cluster stays saturated with a CREST+DFT mix."""
    from autoqchem_plus.engines.crest import CRESTEngine
    from autoqchem_plus.engines.inputs import smiles_to_xyz
    from autoqchem_plus.engines.orca import ORCAEngine
    from autoqchem_plus.featurize.aggregate import aggregate_descriptors_multi

    results = _load(RESULTS, {})
    todo = [m for m in mols[:limit]
            if results.get(f"{m['canonical_smiles']}|orca_crest", {}).get("status") != "done"]
    print(f"orca_crest: {len(todo)} molecules (<= {max_conf} conf/mol within {window_kcal} kcal/mol)")
    if not todo:
        return

    crest = CRESTEngine(binary=CREST_BIN)
    # ORCA carries its own 16G/24h in the JobSpec, so one executor serves both stages;
    # CREST jobs fall back to the executor's lighter 4G/8h defaults.
    orca = ORCAEngine(binary=ORCA_BIN, properties=True, slot_mem="16G", walltime="24:00:00")
    executor = _sge(walltime="08:00:00", mem="4G")

    by_mol = {}                                            # smi -> [dft task ids]
    ctasks = []
    for i, m in enumerate(todo):
        smi = m["canonical_smiles"]
        wd = os.path.join(work, f"crest_{i:03d}")
        os.makedirs(wd, exist_ok=True)
        xyz = os.path.join(wd, "seed.xyz")
        smiles_to_xyz(smi, xyz, "seed")
        ctasks.append({"id": f"crest:{smi}", "kind": "crest", "engine": crest, "xyz": xyz,
                       "wd": wd, "opts": {"pe_shared": 4}, "smi": smi})

    def on_complete(task, out, res):
        # DFT job finished -> nothing to spawn (aggregation runs after the pipeline)
        if task.get("kind") != "crest":
            return None
        smi = task["smi"]
        sel = _select_crest_conformers(out.ensemble_path, max_conf, window_kcal)
        if not sel:
            _checkpoint(f"{smi}|orca_crest", {"engine": "orca", "workflow": "orca_crest",
                        "status": "failed", "detail": "no CREST conformers"})
            return None
        base = os.path.join(os.path.dirname(task["wd"]), "orca_" + os.path.basename(task["wd"]))
        by_mol[smi] = []
        dfts = []
        for j, c in enumerate(sel):
            wd = os.path.join(base, f"c{j}")
            os.makedirs(wd, exist_ok=True)
            xyz = os.path.join(wd, "conf.xyz")
            open(xyz, "w").write(c["xyz"] if isinstance(c, dict) else c)
            tid = f"{smi}##{j}"
            dfts.append({"id": tid, "kind": "dft", "engine": orca, "xyz": xyz, "wd": wd,
                         "opts": {}, "smi": smi})
            by_mol[smi].append(tid)
        return dfts

    smiles_list = [m["canonical_smiles"] for m in todo]

    def detail_fn(inflight_tasks, pending_tasks, results):
        """Per-molecule pipeline status for the live monitor table."""
        pend = {t["id"] for t in pending_tasks}
        run = {t["id"] for t in inflight_tasks}
        rows = []
        for smi in smiles_list:
            cid = f"crest:{smi}"
            if cid in pend:
                rows.append({"smiles": smi, "phase": "CREST", "status": "queued", "detail": ""})
            elif cid in run:
                rows.append({"smiles": smi, "phase": "CREST", "status": "running", "detail": "searching"})
            elif smi in by_mol:                            # CREST done -> DFT on its conformers
                tids = by_mol[smi]
                d = sum(1 for t in tids if t in results and results[t][1].status.value == "done")
                bad = sum(1 for t in tids if t in results and results[t][1].status.value != "done")
                n = len(tids)
                st = ("running" if d + bad < n else ("done" if d else "failed"))
                rows.append({"smiles": smi, "phase": "DFT", "status": st, "detail": f"{d}/{n} conf"})
            elif cid in results:                           # CREST landed but no usable conformers
                rows.append({"smiles": smi, "phase": "CREST", "status": "failed", "detail": "no conformers"})
        return rows

    print(f"  pipelined CREST -> full DFT ({len(ctasks)} molecules)...")
    allout = run_batch(ctasks, executor, on_complete=on_complete, detail_fn=detail_fn,
                       retry_fn=campaign_retry,
                       label="orca_crest · CREST→DFT (wB97-XD/def2-TZVPP/SMD)")

    # aggregate per molecule (min/max/Boltzmann/lowest-E over the DFT conformers)
    n_ok = 0
    for smi, tids in by_mol.items():
        per_conf_rows, energies, conformers = [], [], []
        for tid in tids:
            if tid not in allout:
                continue
            eo, res, t = allout[tid]
            if res.status.value != "done" or eo.energy_h is None:
                continue
            gp = os.path.join(res.output_dir or t["wd"], "job.xyz")
            geom = open(gp).read() if os.path.isfile(gp) else open(t["xyz"]).read()
            per_conf_rows.append(_descriptors(orca, res.output_dir))
            energies.append(eo.energy_h)
            conformers.append({"energy_h": eo.energy_h, "xyz": geom})
        if not conformers:
            _checkpoint(f"{smi}|orca_crest", {"engine": "orca", "workflow": "orca_crest",
                        "status": "failed"})
            continue
        order = sorted(range(len(conformers)), key=lambda k: energies[k])
        conformers = [conformers[k] for k in order]
        descs = aggregate_descriptors_multi([per_conf_rows[k] for k in order],
                                            [energies[k] for k in order])
        _checkpoint(f"{smi}|orca_crest", {
            "engine": "orca", "workflow": "orca_crest", "status": "done",
            "level_of_theory": LEVELS["orca_crest"], "conformer_source": "crest",
            "n_conformers": len(conformers), "energy_h": conformers[0]["energy_h"],
            "descriptors": descs, "conformers": conformers})
        n_ok += 1
    print(f"orca_crest: done ({n_ok} ok)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["geom", "xtb_mlip", "dft_mlip", "orca_crest"])
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--n-conf", type=int, default=5)
    ap.add_argument("--max-conf", type=int, default=10, help="orca_crest: max DFT conformers/mol")
    ap.add_argument("--window-kcal", type=float, default=3.0,
                    help="orca_crest: keep CREST conformers within this of the lowest")
    ap.add_argument("--work", default=None)
    args = ap.parse_args()

    work = args.work or os.path.join(os.environ.get("TMPDIR", "/tmp"), "aqp_acids")
    os.makedirs(work, exist_ok=True)
    mols = json.load(open(ACIDS))["molecules"]
    print(f"{len(mols)} acids; stage={args.stage}; limit={args.limit}; work={work}")

    if args.stage == "geom":
        stage_geom(mols, args.limit, args.n_conf, work)
    elif args.stage in ("xtb_mlip", "dft_mlip"):
        stage_sp_on_mlip(mols, args.limit, work, args.stage)
    elif args.stage == "orca_crest":
        stage_orca_crest(mols, args.limit, work, max_conf=args.max_conf,
                         window_kcal=args.window_kcal)
    return 0


if __name__ == "__main__":
    sys.exit(main())
