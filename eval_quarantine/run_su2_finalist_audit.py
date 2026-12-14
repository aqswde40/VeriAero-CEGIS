"""Tier-H2 Production SU2 v8.6.0 Finalist Audit (24+ Steady-State 51,852-Quad RANS Runs).

Reads ``confirmatory_5arm_n12.json`` and selects 24 unique finalists (18 Arm 4
Pareto winners spanning all 12 held-out scenarios + 6 comparator baseline
winners from Arm 1 / Arm 2 / Arm 3b, deduplicated by ``(design_snap_key, scenario_id)``
with automatic fallback).

For each finalist:
1. Reconstructs airfoil coordinates (18-param Kulfan CST -> 100 pts/side) and
   generates a Re-adaptive 51,852-quad structured Gmsh C-grid (target y+=0.5).
2. Runs locked Section 6.5 steady-state SST-LM RANS Phase-1 (MGLEVEL=3,
   temperature_k=288.15, turb2lam_visc_ratio=5.0) with a Phase-1 Timeout Guard:
   only invokes Phase-2 MGLEVEL=0 polish via
   ``run_case_with_continuation(..., skip_phase1_if_restart_exists=True)`` when
   ``(case_workdir / "restart.dat").is_file()``; otherwise immediately records
   ``UNRESOLVED_NUMERICAL``.
3. Runs live XFoil 6.99 cross-check (free + tripped x_tr=0.05 80/20 blend) at the
   identical (Re, Mach, alpha_deg).
4. Evaluates ``CredibilityEvidenceCard.evaluate_placard(..., verified_tiers=["L", "H1", "H2"])``.
5. Saves incremental checkpoints to ``eval_quarantine/results/su2_finalist_audit.json``
   with ``--resume`` support.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from veriaero.contracts.credibility import CredibilityEvidenceCard  # noqa: E402
from veriaero.contracts.schema import DesignIR  # noqa: E402
from veriaero.contracts.types import HostProvenance, SolverStatus  # noqa: E402
from veriaero.physics.airfoil_cst import kulfan_dict_to_coordinates  # noqa: E402
from veriaero.solvers.su2_runner import (  # noqa: E402
    SU2ConvergenceReport,
    SU2Runner,
    generate_airfoil_cgrid_su2_with_metrics,
    write_su2_rans_cfg,
)
from veriaero.solvers.xfoil_runner import XFoilRunner  # noqa: E402
from veriaero.stage_b.turbo import design_snap_key  # noqa: E402

COMPARATOR_ARMS: tuple[str, ...] = (
    "arm1_fixed_bom",
    "arm2_stage_c_only",
    "arm3b_corpus_ret",
)


def _rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _pt_snap_key(pt: Mapping[str, Any]) -> str:
    if "design_ir" in pt and pt["design_ir"]:
        ir = DesignIR.model_validate(pt["design_ir"])
        return design_snap_key(ir)
    return f"{pt.get('design_id', '')}|{sorted((pt.get('selected_skus') or {}).items())}"


def _build_finalist_entry(
    idx: int,
    scenario_id: str,
    arm_id: str,
    pt: Mapping[str, Any],
    snap_key: str,
) -> dict[str, Any]:
    xfoil_sum = pt.get("xfoil_gl8_summary") or {}
    alpha_2d = xfoil_sum.get("alpha_2d_deg")
    alpha_deg = float(alpha_2d if alpha_2d is not None else pt.get("alpha_cruise_deg", 2.0))
    re_val = pt.get("re_mac")
    if re_val is None:
        re_val = xfoil_sum.get("re_station", 400_000.0)
    reynolds = float(re_val)
    mach = float(pt.get("mach") or (24.0 / 340.3))
    cl_cruise = float(pt.get("cl_cruise") or xfoil_sum.get("cl_oas") or 0.5)
    k_max_tilde = float(pt.get("k_max_tilde") or 0.0)
    res_h1_status = str(pt.get("res_h1_status") or SolverStatus.RESOLVED_PASS.value)
    design_id = str(pt["design_id"])

    return {
        "case_index": int(idx),
        "case_id": f"{idx:02d}_{scenario_id}_{arm_id}_{design_id}",
        "scenario_id": scenario_id,
        "arm_id": arm_id,
        "design_id": design_id,
        "snap_key": snap_key,
        "selected_skus": dict(pt.get("selected_skus") or {}),
        "topology": dict(pt.get("topology") or {}),
        "objectives": dict(pt.get("objectives") or {}),
        "design_ir": dict(pt["design_ir"]),
        "alpha_deg": alpha_deg,
        "alpha_cruise_deg": float(pt.get("alpha_cruise_deg", alpha_deg)),
        "reynolds": reynolds,
        "mach": mach,
        "cl_cruise": cl_cruise,
        "k_max_tilde": k_max_tilde,
        "res_h1_status": res_h1_status,
        "xfoil_gl8_summary": dict(xfoil_sum),
    }


def select_su2_finalists(
    ablation_data: Mapping[str, Any],
    n_runs: int = 24,
) -> list[dict[str, Any]]:
    """Select ``n_runs`` unique finalists (18 Arm 4 + 6 comparator) deduplicated by ``(snap_key, scenario_id)``."""
    results = ablation_data.get("results", {})
    scen_ids = sorted(results.keys())
    if not scen_ids:
        return []

    target_arm4 = max(1, int(round(0.75 * int(n_runs))))
    target_comp = max(0, int(n_runs) - target_arm4)

    seen_pairs: set[tuple[str, str]] = set()
    chosen_raw: list[tuple[str, str, Mapping[str, Any], str]] = []

    def _sorted_pareto(pts: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        return sorted(
            pts,
            key=lambda p: (
                float((p.get("objectives") or {}).get("verified_range_km", 0.0)),
                -float((p.get("objectives") or {}).get("domestic_bom_cost_usd", 0.0)),
            ),
            reverse=True,
        )

    # 1. Round-robin Arm 4 Pareto winners across all scenarios up to target_arm4
    arm4_queues: dict[str, list[Mapping[str, Any]]] = {
        sid: _sorted_pareto(list((results[sid].get("arm4_veriaero") or {}).get("pareto_points") or []))
        for sid in scen_ids
    }
    arm4_picked = 0
    made_progress = True
    while arm4_picked < target_arm4 and made_progress:
        made_progress = False
        for sid in scen_ids:
            if arm4_picked >= target_arm4:
                break
            q = arm4_queues[sid]
            while q:
                pt = q.pop(0)
                skey = _pt_snap_key(pt)
                pair = (skey, sid)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    chosen_raw.append((sid, "arm4_veriaero", pt, skey))
                    arm4_picked += 1
                    made_progress = True
                    break

    # 2. Round-robin comparator baseline winners (Arm 1, Arm 2, Arm 3b) across scenarios
    comp_queues: dict[tuple[str, str], list[Mapping[str, Any]]] = {
        (arm, sid): _sorted_pareto(list((results[sid].get(arm) or {}).get("pareto_points") or []))
        for arm in COMPARATOR_ARMS
        for sid in scen_ids
    }
    comp_picked = 0
    made_progress = True
    scen_offset = 0
    while comp_picked < target_comp and made_progress:
        made_progress = False
        for arm in COMPARATOR_ARMS:
            if comp_picked >= target_comp:
                break
            for k in range(len(scen_ids)):
                sid = scen_ids[(scen_offset + k) % len(scen_ids)]
                q = comp_queues[(arm, sid)]
                picked_here = False
                while q:
                    pt = q.pop(0)
                    skey = _pt_snap_key(pt)
                    pair = (skey, sid)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        chosen_raw.append((sid, arm, pt, skey))
                        comp_picked += 1
                        scen_offset += 1
                        made_progress = True
                        picked_here = True
                        break
                if picked_here:
                    break

    # 3. Fallback across all remaining unique Pareto candidates if < n_runs
    if len(chosen_raw) < int(n_runs):
        fallback_arms = (
            "arm4_veriaero",
            "arm3b_corpus_ret",
            "arm2_stage_c_only",
            "arm1_fixed_bom",
            "arm3a_cold_turbo",
        )
        for arm in fallback_arms:
            for sid in scen_ids:
                if len(chosen_raw) >= int(n_runs):
                    break
                pts = _sorted_pareto(list((results[sid].get(arm) or {}).get("pareto_points") or []))
                for pt in pts:
                    if len(chosen_raw) >= int(n_runs):
                        break
                    skey = _pt_snap_key(pt)
                    pair = (skey, sid)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        chosen_raw.append((sid, arm, pt, skey))

    return [
        _build_finalist_entry(idx, sid, arm, pt, skey)
        for idx, (sid, arm, pt, skey) in enumerate(chosen_raw[: int(n_runs)])
    ]


def run_single_su2_case(
    finalist: Mapping[str, Any],
    workdir: Path,
    max_iter: int = 3500,
    polish_iter: int = 2500,
    timeout_s: float = 900.0,
    omp_threads: int = 4,
    su2_runner: SU2Runner | None = None,
    xfoil_runner: XFoilRunner | None = None,
    cgrid_fn: Callable[..., Any] = generate_airfoil_cgrid_su2_with_metrics,
) -> dict[str, Any]:
    """Execute C-grid meshing, Phase-1/2 SU2 RANS with timeout guard, & XFoil cross-check."""
    t0 = time.perf_counter()
    case_id = str(finalist["case_id"])
    case_dir = workdir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    ir = DesignIR.model_validate(finalist["design_ir"])
    coords = kulfan_dict_to_coordinates(ir.airfoil_cst, n_points_per_side=100)
    reynolds = float(finalist["reynolds"])
    mach = float(finalist["mach"])
    alpha_deg = float(finalist["alpha_deg"])

    mesh_filename = "airfoil_cgrid.su2"
    cgrid_rep = cgrid_fn(
        airfoil_coords=coords,
        out_su2_path=case_dir / mesh_filename,
        chord=1.0,
        farfield_radius=20.0,
        n_airfoil_half=131,
        n_wake_pts=45,
        n_normal_pts=150,
        reynolds=reynolds,
        target_yplus=0.5,
    )

    runner = su2_runner or SU2Runner(omp_threads=int(omp_threads), timeout_s=float(timeout_s))
    phase1_cfg = case_dir / "rans_phase1_mg3.cfg"
    write_su2_rans_cfg(
        cfg_path=phase1_cfg,
        mesh_filename=mesh_filename,
        mach=mach,
        reynolds=reynolds,
        alpha_deg=alpha_deg,
        reynolds_length=1.0,
        max_iter=int(max_iter),
        temperature_k=288.15,
        turb2lam_visc_ratio=5.0,
        enable_transition=True,
        restart_sol=False,
        mg_level=3,
        mg_cycle="V_CYCLE",
        conv_minval=-7.0,
        conv_startiter=max(int(max_iter), 500),
    )
    su2_status, su2_report, su2_err = runner.run_case(workdir=case_dir, cfg_filename=phase1_cfg.name)
    phase_used = "phase1_mg3"

    if su2_status != SolverStatus.RESOLVED_PASS:
        restart_path = case_dir / "restart.dat"
        if not restart_path.is_file():
            # Phase-1 Timeout Guard: never re-run Phase-1 if restart.dat was not produced.
            su2_status = SolverStatus.UNRESOLVED_NUMERICAL
            phase_used = "phase1_mg3_aborted_no_restart"
        else:
            phase_used = "phase1_plus_phase2_mg0"
            su2_status, su2_report, su2_err = runner.run_case_with_continuation(
                workdir=case_dir,
                mesh_filename=mesh_filename,
                mach=mach,
                reynolds=reynolds,
                alpha_deg=alpha_deg,
                reynolds_length=1.0,
                turb2lam_visc_ratio=5.0,
                warmstart_iters=int(max_iter),
                max_iter=int(polish_iter),
                skip_phase1_if_restart_exists=True,
            )

    # Live Tier-H1 XFoil cross-check (free + tripped x_tr=0.05 80/20 blend) at identical (Re, Mach, alpha)
    xf = xfoil_runner or XFoilRunner()
    xf_free = xf.run_polar(
        airfoil_coords=coords,
        reynolds=reynolds,
        mach=mach,
        alphas_deg=[alpha_deg],
        x_tr_trip=None,
    )
    xf_trip = xf.run_polar(
        airfoil_coords=coords,
        reynolds=reynolds,
        mach=mach,
        alphas_deg=[alpha_deg],
        x_tr_trip=0.05,
    )

    xfoil_crosscheck: dict[str, Any] = {
        "free_status": xf_free.status.value,
        "trip_status": xf_trip.status.value,
        "cl_free": None,
        "cd_free": None,
        "cl_trip": None,
        "cd_trip": None,
        "cl_blended_80_20": None,
        "cd_blended_80_20": None,
    }
    if xf_free.status == SolverStatus.RESOLVED_PASS and xf_free.points:
        pt_f = min(xf_free.points, key=lambda p: abs(p.alpha_deg - alpha_deg))
        xfoil_crosscheck["cl_free"] = float(pt_f.cl)
        xfoil_crosscheck["cd_free"] = float(pt_f.cd)
    if xf_trip.status == SolverStatus.RESOLVED_PASS and xf_trip.points:
        pt_t = min(xf_trip.points, key=lambda p: abs(p.alpha_deg - alpha_deg))
        xfoil_crosscheck["cl_trip"] = float(pt_t.cl)
        xfoil_crosscheck["cd_trip"] = float(pt_t.cd)
    if xfoil_crosscheck["cd_free"] is not None and xfoil_crosscheck["cd_trip"] is not None:
        xfoil_crosscheck["cd_blended_80_20"] = float(
            0.80 * xfoil_crosscheck["cd_free"] + 0.20 * xfoil_crosscheck["cd_trip"]
        )
        xfoil_crosscheck["cl_blended_80_20"] = float(
            0.80 * xfoil_crosscheck["cl_free"] + 0.20 * xfoil_crosscheck["cl_trip"]
        )

    res_h1_status = SolverStatus(finalist.get("res_h1_status", SolverStatus.RESOLVED_PASS.value))
    card = CredibilityEvidenceCard.evaluate_placard(
        design_id=str(finalist["design_id"]),
        oracle_statuses=[SolverStatus.RESOLVED_PASS, res_h1_status, su2_status],
        local_mach=mach,
        min_reynolds=reynolds,
        k_max_tilde=float(finalist.get("k_max_tilde", 0.0)),
        verified_tiers=["L", "H1", "H2"],
    )

    su2_dict: dict[str, Any]
    if isinstance(su2_report, SU2ConvergenceReport):
        su2_dict = {
            "gate_tier": su2_report.gate_tier,
            "passed": bool(su2_report.passed),
            "final_log10_rms_rho": float(su2_report.final_log10_rms_rho),
            "final_log10_rms_rhou": (
                float(su2_report.final_log10_rms_rhou)
                if su2_report.final_log10_rms_rhou is not None
                else None
            ),
            "cl_final": float(su2_report.cl_final) if math.isfinite(su2_report.cl_final) else None,
            "cd_final": float(su2_report.cd_final) if math.isfinite(su2_report.cd_final) else None,
            "cl_delta_window": float(su2_report.cl_delta_window) if math.isfinite(su2_report.cl_delta_window) else None,
            "cd_delta_window": float(su2_report.cd_delta_window) if math.isfinite(su2_report.cd_delta_window) else None,
            "mean_yplus": float(su2_report.mean_yplus) if su2_report.mean_yplus is not None else None,
            "iterations_completed": int(su2_report.iterations_completed),
            "reason": su2_report.reason,
        }
    else:
        su2_dict = {
            "gate_tier": "UNRESOLVED_NUMERICAL",
            "passed": False,
            "reason": su2_err or "SU2 failed",
        }

    cl_rel_diff = None
    cd_rel_diff = None
    if su2_dict.get("cl_final") is not None and xfoil_crosscheck["cl_blended_80_20"] not in (None, 0.0):
        cl_ref = float(xfoil_crosscheck["cl_blended_80_20"])
        cl_rel_diff = abs(float(su2_dict["cl_final"]) - cl_ref) / max(abs(cl_ref), 1e-6)
    if su2_dict.get("cd_final") is not None and xfoil_crosscheck["cd_blended_80_20"] not in (None, 0.0):
        cd_ref = float(xfoil_crosscheck["cd_blended_80_20"])
        cd_rel_diff = abs(float(su2_dict["cd_final"]) - cd_ref) / max(abs(cd_ref), 1e-6)

    return {
        "case_index": int(finalist["case_index"]),
        "case_id": case_id,
        "scenario_id": str(finalist["scenario_id"]),
        "arm_id": str(finalist["arm_id"]),
        "design_id": str(finalist["design_id"]),
        "snap_key": str(finalist["snap_key"]),
        "selected_skus": dict(finalist["selected_skus"]),
        "topology": dict(finalist["topology"]),
        "objectives": dict(finalist["objectives"]),
        "operating_point": {
            "reynolds": reynolds,
            "mach": mach,
            "alpha_deg": alpha_deg,
            "alpha_cruise_deg": float(finalist["alpha_cruise_deg"]),
            "cl_cruise": float(finalist["cl_cruise"]),
            "temperature_k": 288.15,
            "turb2lam_visc_ratio": 5.0,
        },
        "cgrid": {
            "n_quads": int(cgrid_rep.n_quads),
            "min_scaled_jacobian": float(cgrid_rep.min_scaled_jacobian),
            "first_layer_dy": float(cgrid_rep.first_layer_dy),
            "progression_normal": float(cgrid_rep.progression_normal),
            "estimated_yplus": float(cgrid_rep.estimated_yplus) if cgrid_rep.estimated_yplus is not None else None,
        },
        "su2_status": su2_status.value,
        "phase_used": phase_used,
        "su2_report": su2_dict,
        "su2_error": su2_err,
        "xfoil_crosscheck": xfoil_crosscheck,
        "h1_xfoil_gl8_summary": dict(finalist.get("xfoil_gl8_summary") or {}),
        "cl_rel_diff_vs_xfoil": float(cl_rel_diff) if cl_rel_diff is not None else None,
        "cd_rel_diff_vs_xfoil": float(cd_rel_diff) if cd_rel_diff is not None else None,
        "credibility_card": card.model_dump(),
        "wall_s": float(time.perf_counter() - t0),
    }


def _summarize_audit(cases: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(cases)
    strict = sum(1 for c in cases if c["su2_report"].get("gate_tier") == "STRICT_PASS")
    lsb = sum(1 for c in cases if c["su2_report"].get("gate_tier") == "LSB_DAMPED_PASS")
    unres = sum(1 for c in cases if c["su2_status"] == SolverStatus.UNRESOLVED_NUMERICAL.value)
    passed = sum(1 for c in cases if c["su2_status"] == SolverStatus.RESOLVED_PASS.value)
    yplus_vals = [
        float(c["su2_report"]["mean_yplus"])
        for c in cases
        if c["su2_report"].get("mean_yplus") is not None
    ]
    cl_diffs = [float(c["cl_rel_diff_vs_xfoil"]) for c in cases if c.get("cl_rel_diff_vs_xfoil") is not None]
    cd_diffs = [float(c["cd_rel_diff_vs_xfoil"]) for c in cases if c.get("cd_rel_diff_vs_xfoil") is not None]
    placards = {
        lvl: sum(1 for c in cases if c["credibility_card"]["placard_level"] == lvl)
        for lvl in ("GREEN", "AMBER", "RED")
    }
    return {
        "n_cases": int(n),
        "resolved_pass_count": int(passed),
        "strict_pass_count": int(strict),
        "lsb_damped_pass_count": int(lsb),
        "unresolved_numerical_count": int(unres),
        "pass_rate": float(passed / max(n, 1)),
        "mean_yplus_max": float(max(yplus_vals)) if yplus_vals else None,
        "median_cl_rel_diff": float(np.median(cl_diffs)) if cl_diffs else None,
        "median_cd_rel_diff": float(np.median(cd_diffs)) if cd_diffs else None,
        "placard_counts": placards,
    }


def _worker_run_case(task: tuple[dict[str, Any], Path, int, int, float, int]) -> dict[str, Any]:
    finalist, workdir, max_iter, polish_iter, timeout_s, omp_threads = task
    return run_single_su2_case(
        finalist=finalist,
        workdir=workdir,
        max_iter=max_iter,
        polish_iter=polish_iter,
        timeout_s=timeout_s,
        omp_threads=omp_threads,
    )


def run_su2_finalist_audit(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    ablation_data = json.loads(args.ablation_json.read_text(encoding="utf-8"))
    finalists = select_su2_finalists(ablation_data, n_runs=int(args.n_runs))
    provenance = HostProvenance.capture(worker_count=int(args.workers))

    print(
        f"[SU2 Finalist Audit] host={provenance.host_id} | git={provenance.git_commit} "
        f"| selected={len(finalists)} | workers={args.workers}x{args.omp_threads} "
        f"| max_iter={args.max_iter} | polish_iter={args.polish_iter} | timeout={args.timeout}s",
        flush=True,
    )

    completed_by_id: dict[str, dict[str, Any]] = {}
    prior_wall_s = 0.0
    if args.resume and args.out_json.is_file():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        for c in prev.get("cases", []):
            completed_by_id[str(c["case_id"])] = c
        prior_wall_s = float(prev.get("config", {}).get("total_wall_s", 0.0))
        print(f"[Resume] Loaded {len(completed_by_id)} completed SU2 cases from {args.out_json}", flush=True)

    pending = [f for f in finalists if not (args.resume and f["case_id"] in completed_by_id)]

    def _flush_checkpoint() -> dict[str, Any]:
        ordered = [completed_by_id[f["case_id"]] for f in finalists if f["case_id"] in completed_by_id]
        payload = {
            "schema_version": "1.0.0",
            "host_provenance": provenance.model_dump(),
            "config": {
                "ablation_json": _rel_path(args.ablation_json),
                "n_runs": int(len(finalists)),
                "max_iter": int(args.max_iter),
                "polish_iter": int(args.polish_iter),
                "timeout_s": float(args.timeout),
                "workers": int(args.workers),
                "omp_threads": int(args.omp_threads),
                "workdir": _rel_path(args.workdir),
                "total_wall_s": float(prior_wall_s + (time.perf_counter() - t_all)),
            },
            "summary": _summarize_audit(ordered),
            "cases": ordered,
        }
        _atomic_write_json(args.out_json, payload)
        return payload

    if pending:
        if int(args.workers) > 1 and len(pending) > 1:
            with ProcessPoolExecutor(
                max_workers=int(args.workers),
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                fut_map = {
                    pool.submit(
                        _worker_run_case,
                        (
                            f,
                            args.workdir,
                            int(args.max_iter),
                            int(args.polish_iter),
                            float(args.timeout),
                            int(args.omp_threads),
                        ),
                    ): f["case_id"]
                    for f in pending
                }
                for fut in as_completed(fut_map):
                    res = fut.result()
                    completed_by_id[res["case_id"]] = res
                    _flush_checkpoint()
                    print(
                        f"  [{len(completed_by_id):2d}/{len(finalists)}] {res['case_id']} -> "
                        f"{res['su2_report'].get('gate_tier')} | y+={res['su2_report'].get('mean_yplus')} "
                        f"| placard={res['credibility_card']['placard_level']} | wall={res['wall_s']:.1f}s",
                        flush=True,
                    )
        else:
            for f in pending:
                res = run_single_su2_case(
                    finalist=f,
                    workdir=args.workdir,
                    max_iter=int(args.max_iter),
                    polish_iter=int(args.polish_iter),
                    timeout_s=float(args.timeout),
                    omp_threads=int(args.omp_threads),
                )
                completed_by_id[res["case_id"]] = res
                _flush_checkpoint()
                print(
                    f"  [{len(completed_by_id):2d}/{len(finalists)}] {res['case_id']} -> "
                    f"{res['su2_report'].get('gate_tier')} | y+={res['su2_report'].get('mean_yplus')} "
                    f"| placard={res['credibility_card']['placard_level']} | wall={res['wall_s']:.1f}s",
                    flush=True,
                )

    final_payload = _flush_checkpoint()
    print(f"[DONE] Saved SU2 finalist audit to {args.out_json} in {final_payload['config']['total_wall_s']:.1f}s", flush=True)
    return final_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier-H2 SU2 v8.6.0 finalist audit on C2-WSL2.")
    parser.add_argument(
        "--ablation-json",
        type=Path,
        default=REPO_ROOT / "eval_quarantine" / "results" / "confirmatory_5arm_n12.json",
    )
    parser.add_argument("--n-runs", type=int, default=24)
    parser.add_argument("--max-iter", type=int, default=3500)
    parser.add_argument("--polish-iter", type=int, default=2500)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--workdir", type=Path, default=REPO_ROOT / "outputs" / "su2_finalist_audit")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "eval_quarantine" / "results" / "su2_finalist_audit.json",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_su2_finalist_audit(args)


if __name__ == "__main__":
    main()
