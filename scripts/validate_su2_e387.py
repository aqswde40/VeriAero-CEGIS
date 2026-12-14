"""Tier-H2 SU2 v8.6.0 Multi-Airfoil Validation Parity Check Script.

Generates structured quadrilateral C-grids using Gmsh (`gmsh==4.15.2`), writes
locked Section 6.5 steady-state SST-LM RANS configs (`TIME_DOMAIN= NO`, `L2ROE`,
`BOUNDED_SCALAR`, `WEIGHTED_LEAST_SQUARES`), and runs `bin/SU2_CFD` with the
momentum-aware dual low-Re pass gate (`STRICT_PASS` / `LSB_DAMPED_PASS`) on C2-WSL2.

Validates up to 5 core benchmark airfoils against published NASA & UIUC wind-tunnel data:
  1. Eppler E387 (`Re=2.0e5, α=4.0°, M=0.06`) — NASA TM-4062 LTPT & UIUC Vol 1 E387A.DRG
  2. NACA 0012 (`Re=6.0e6, α=0.0°, M=0.15`) — NASA Turbulence Modeling Resource (TMR)
  3. SD7062 (`Re=4.0e5, α=3.0°, M=0.07`) — UIUC Vol 3 SD7062B.DRG (25 kg UAV baseline)
  4. SD7037 (`Re=3.0e5, α=3.0°, M=0.06`) — UIUC Vol 1 SD7037A.DRG (low-Re sailplane LSB)
  5. Clark Y (`Re=4.0e5, α=3.2°, M=0.07`) — UIUC Vol 3 CLARKYB.DRG (classic flat-bottom)

Optional high-Re NACA extension cases (`--cases naca_ext` or `--cases all_with_naca`):
  6. NACA 4415 (`Re=1.0e6, α=4.0°, M=0.10`) — OSU/NREL NREL/TP-442-6472 & XFoil N_crit=9
  7. NACA 2412 (`Re=1.0e6, α=4.0°, M=0.10`) — NACA TN-1945/TR-824 & XFoil N_crit=9
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Literal

import aerosandbox as asb
import numpy as np

from veriaero.contracts.types import HostProvenance, SolverStatus
from veriaero.solvers.su2_runner import (
    SU2Runner,
    generate_airfoil_cgrid_su2_with_metrics,
    write_su2_rans_cfg,
)
from veriaero.solvers.xfoil_runner import XFoilRunner


@dataclass(frozen=True)
class ValidationCase:
    case_name: str
    airfoil: str
    alpha_deg: float
    reynolds: float
    mach: float
    turb2lam_visc_ratio: float
    ref_source: str
    ref_cl: float
    ref_cd: float
    cl_band: tuple[float, float]
    cd_band: tuple[float, float]
    ref_kind: Literal["wind_tunnel", "xfoil_ncrit9"] = "wind_tunnel"


ALL_CASES: tuple[ValidationCase, ...] = (
    ValidationCase(
        case_name="e387_re2e5_a4",
        airfoil="e387",
        alpha_deg=4.0,
        reynolds=2.0e5,
        mach=0.06,
        turb2lam_visc_ratio=5.0,
        ref_source="NASA TM-4062 LTPT & UIUC Vol 1 E387A.DRG (Re=202.3k, interp a=4.0 deg)",
        ref_cl=0.738,
        ref_cd=0.0130,
        cl_band=(0.65, 0.85),
        cd_band=(0.0085, 0.0200),
        ref_kind="wind_tunnel",
    ),
    ValidationCase(
        case_name="naca0012_tmr_re6e6_a0",
        airfoil="naca0012",
        alpha_deg=0.0,
        reynolds=6.0e6,
        mach=0.15,
        turb2lam_visc_ratio=100.0,
        ref_source="NASA TMR 2DN00 NACA 0012 (Re=6.0e6, a=0.0 deg; free-trans N_crit=9 XFoil=0.00511; fully-turb SST=0.00819)",
        ref_cl=0.000,
        ref_cd=0.00511,
        cl_band=(-0.005, 0.005),
        cd_band=(0.0048, 0.0095),
        ref_kind="wind_tunnel",
    ),
    ValidationCase(
        case_name="sd7062_re4e5_a3",
        airfoil="sd7062",
        alpha_deg=3.0,
        reynolds=4.0e5,
        mach=0.07,
        turb2lam_visc_ratio=5.0,
        ref_source="UIUC Vol 3 SD7062B.DRG (Re=399.9k, interp a=3.0 deg; UAV baseline)",
        ref_cl=0.806,
        ref_cd=0.0105,
        cl_band=(0.70, 0.92),
        cd_band=(0.0075, 0.0155),
        ref_kind="wind_tunnel",
    ),
    ValidationCase(
        case_name="sd7037_re3e5_a3",
        airfoil="sd7037",
        alpha_deg=3.0,
        reynolds=3.0e5,
        mach=0.06,
        turb2lam_visc_ratio=5.0,
        ref_source="UIUC Vol 1 SD7037A.DRG (Re=302.1k, a=3.01 deg)",
        ref_cl=0.595,
        ref_cd=0.0080,
        cl_band=(0.50, 0.76),
        cd_band=(0.0055, 0.0130),
        ref_kind="wind_tunnel",
    ),
    ValidationCase(
        case_name="clarky_re4e5_a3p2",
        airfoil="clarky",
        alpha_deg=3.2,
        reynolds=4.0e5,
        mach=0.07,
        turb2lam_visc_ratio=5.0,
        ref_source="UIUC Vol 3 CLARKYB.DRG (Re=399.9k, a=3.21 deg)",
        ref_cl=0.696,
        ref_cd=0.0086,
        cl_band=(0.60, 0.84),
        cd_band=(0.0065, 0.0130),
        ref_kind="wind_tunnel",
    ),
)

EXTENSION_CASES: tuple[ValidationCase, ...] = (
    ValidationCase(
        case_name="naca4415_re1e6_a4",
        airfoil="naca4415",
        alpha_deg=4.0,
        reynolds=1.0e6,
        mach=0.10,
        turb2lam_visc_ratio=25.0,
        ref_source="OSU/NREL NREL/TP-442-6472 (Re=1.0M clean CDp~0.008-0.010) & XFoil N_crit=9 (CL=0.932, CD=0.00785)",
        ref_cl=0.932,
        ref_cd=0.00785,
        cl_band=(0.80, 1.05),
        cd_band=(0.0060, 0.0110),
        ref_kind="wind_tunnel",
    ),
    ValidationCase(
        case_name="naca2412_re1e6_a4",
        airfoil="naca2412",
        alpha_deg=4.0,
        reynolds=1.0e6,
        mach=0.10,
        turb2lam_visc_ratio=25.0,
        ref_source="NACA TN-1945/TR-824 (Re=0.7M-3.0M L/D~100) & XFoil N_crit=9 (CL=0.721, CD=0.00705)",
        ref_cl=0.721,
        ref_cd=0.00705,
        cl_band=(0.62, 0.82),
        cd_band=(0.0055, 0.0095),
        ref_kind="wind_tunnel",
    ),
)


def _select_cases(spec: str) -> list[ValidationCase]:
    token = spec.strip().lower()
    if token == "all":
        return list(ALL_CASES)
    if token == "core":
        return list(ALL_CASES[:2])
    if token == "top3":
        return list(ALL_CASES[:3])
    if token == "naca_ext":
        return list(EXTENSION_CASES)
    if token == "all_with_naca":
        return list(ALL_CASES) + list(EXTENSION_CASES)
    wanted = {t.strip().lower() for t in token.split(",") if t.strip()}
    combined = ALL_CASES + EXTENSION_CASES
    selected = [
        c
        for c in combined
        if c.case_name.lower() in wanted or c.airfoil.lower() in wanted
    ]
    if not selected:
        valid = ", ".join(c.airfoil for c in combined)
        raise SystemExit(
            f"No cases matched --cases '{spec}'. Valid: all, core, top3, naca_ext, all_with_naca, or subset of [{valid}]"
        )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-H2 SU2 multi-airfoil validation parity check")
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("outputs/su2_validation"),
        help="Root directory for SU2 validation cases",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="all",
        help=(
            "Cases to run: 'all' (5 core airfoils), 'top3', 'core' (E387+0012), "
            "'naca_ext' (NACA 4415+2412 Re=1e6), 'all_with_naca' (7 airfoils), "
            "or comma-separated names (e.g. 'e387,sd7062,naca4415')"
        ),
    )
    parser.add_argument(
        "--mesh-only",
        action="store_true",
        help="Generate and verify Gmsh C-grids + SU2 .cfg files without invoking SU2_CFD",
    )
    parser.add_argument(
        "--coarse",
        action="store_true",
        help="Use fast coarse mesh density (~7k cells) instead of production ~52k cells",
    )
    parser.add_argument(
        "--cfl-max",
        type=float,
        default=50.0,
        help="Upper adaptive CFL cap for SU2 implicit multigrid solver (default: 50.0)",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=8000,
        help="Maximum SU2 steady-state iterations (default: 8000)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        help="Per-case SU2 subprocess timeout in seconds (default: 900)",
    )
    parser.add_argument(
        "--continuation-fallback",
        action="store_true",
        help="If single-shot MG3 SST-LM fails the convergence gate, polish from restart.dat with MGLEVEL=0 locked SST-LM",
    )
    parser.add_argument(
        "--polish-iter",
        type=int,
        default=3000,
        help="Phase-2 MGLEVEL=0 polish iteration budget when --continuation-fallback triggers (default: 3000)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Concurrent SU2 case workers (default: 2 concurrent cases x 4 OpenMP threads = 8 cores)",
    )
    parser.add_argument(
        "--omp-threads",
        type=int,
        default=4,
        help="OpenMP threads per SU2_CFD process (default: 4)",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional output path for JSON parity summary (defaults to data/validation/su2_day3_parity.json on production runs)",
    )
    parser.add_argument(
        "--turb2lam-override",
        type=float,
        default=None,
        help="Optional override for FREESTREAM_TURB2LAMVISCRATIO across selected cases (default: per-case value)",
    )
    args = parser.parse_args()

    cases = _select_cases(args.cases)
    grid_kwargs = (
        {"n_airfoil_half": 51, "n_wake_pts": 23, "n_normal_pts": 75}
        if args.coarse
        else {"n_airfoil_half": 131, "n_wake_pts": 45, "n_normal_pts": 150}
    )

    xfoil = XFoilRunner()
    prepared: list[tuple[ValidationCase, Path, Path, Path, dict[str, Any]]] = []

    # Step 1: Sequentially generate Gmsh C-grids (Gmsh is not thread-safe) + XFoil refs
    for case in cases:
        case_dir = args.workdir / case.case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        mesh_path = case_dir / f"{case.airfoil}_cgrid.su2"
        cfg_path = case_dir / "rans_steady.cfg"

        coords = np.asarray(asb.Airfoil(case.airfoil).coordinates, dtype=float)
        cgrid = generate_airfoil_cgrid_su2_with_metrics(
            coords,
            mesh_path,
            chord=1.0,
            farfield_radius=20.0,
            reynolds=case.reynolds,
            target_yplus=0.5,
            **grid_kwargs,
        )
        t2l_val = (
            float(args.turb2lam_override)
            if args.turb2lam_override is not None
            else case.turb2lam_visc_ratio
        )
        write_su2_rans_cfg(
            cfg_path=cfg_path,
            mesh_filename=mesh_path.name,
            mach=case.mach,
            reynolds=case.reynolds,
            alpha_deg=case.alpha_deg,
            turb2lam_visc_ratio=t2l_val,
            max_iter=args.max_iter,
            cfl_max=args.cfl_max,
        )
        print(
            f"[{case.case_name}] Gmsh C-grid: {mesh_path} ({mesh_path.stat().st_size} bytes, "
            f"{cgrid.n_quads} quads, minSJ={cgrid.min_scaled_jacobian:.3f}) | cfg: {cfg_path}",
            flush=True,
        )

        # Optional live XFoil reference cross-check when binary exists
        xfoil_ref: dict[str, float] | None = None
        if xfoil.is_available():
            try:
                xf_res = xfoil.run_polar(
                    coords,
                    reynolds=case.reynolds,
                    mach=case.mach,
                    alphas_deg=[case.alpha_deg],
                )
                if xf_res.status == SolverStatus.RESOLVED_PASS and xf_res.points:
                    pt = xf_res.points[0]
                    xfoil_ref = {
                        "cl": round(float(pt.cl), 5),
                        "cd": round(float(pt.cd), 6),
                        "top_xtr": round(float(pt.top_xtr), 4),
                        "bot_xtr": round(float(pt.bot_xtr), 4),
                    }
            except Exception:
                xfoil_ref = None

        case_entry: dict[str, Any] = {
            "case_name": case.case_name,
            "airfoil": case.airfoil,
            "alpha_deg": case.alpha_deg,
            "reynolds": case.reynolds,
            "mach": case.mach,
            "turb2lam_visc_ratio": t2l_val,
            "ref_kind": case.ref_kind,
            "cfl_max": args.cfl_max,
            "omp_threads": args.omp_threads,
            "continuation_used": False,
            "mesh_n_quads": cgrid.n_quads,
            "mesh_min_scaled_jacobian": cgrid.min_scaled_jacobian,
            "mesh_est_yplus": cgrid.estimated_yplus,
            "wind_tunnel_ref": {
                "ref_kind": case.ref_kind,
                "source": case.ref_source,
                "cl": case.ref_cl,
                "cd": case.ref_cd,
                "cl_band": list(case.cl_band),
                "cd_band": list(case.cd_band),
            },
            "xfoil_ref": xfoil_ref,
        }
        prepared.append((case, case_dir, mesh_path, cfg_path, case_entry))

    def _run_prepared(item: tuple[ValidationCase, Path, Path, Path, dict[str, Any]]) -> dict[str, Any]:
        case, case_dir, mesh_path, cfg_path, case_entry = item
        if args.mesh_only:
            return case_entry

        runner = SU2Runner(omp_threads=args.omp_threads, timeout_s=args.timeout)
        xfoil_ref = case_entry["xfoil_ref"]
        t0 = time.perf_counter()
        status, report, reason = runner.run_case(workdir=case_dir, cfg_filename=cfg_path.name)
        continuation_used = False
        if status != SolverStatus.RESOLVED_PASS and args.continuation_fallback:
            print(
                f"[{case.case_name}] Phase-1 MG3 not yet settled ({reason}); "
                f"launching Phase-2 MGLEVEL=0 locked SST-LM polish ({args.polish_iter} iters)...",
                flush=True,
            )
            status, report, reason = runner.run_case_with_continuation(
                workdir=case_dir,
                mesh_filename=mesh_path.name,
                mach=case.mach,
                reynolds=case.reynolds,
                alpha_deg=case.alpha_deg,
                turb2lam_visc_ratio=float(case_entry["turb2lam_visc_ratio"]),
                max_iter=args.polish_iter,
                cfl_max=args.cfl_max,
                skip_phase1_if_restart_exists=True,
            )
            continuation_used = True
        wall_s = time.perf_counter() - t0
        lines = [f"[{case.case_name}] SU2 Status: {status.value} ({wall_s:.1f}s, -t {args.omp_threads})"]
        case_entry["status"] = status.value
        case_entry["wall_time_s"] = round(wall_s, 2)
        case_entry["continuation_used"] = continuation_used
        case_entry["note"] = reason

        if report is not None:
            yp_str = f"{report.mean_yplus:.3f}" if report.mean_yplus is not None else "n/a"
            rhou_str = (
                f"{report.final_log10_rms_rhou:.2f}"
                if report.final_log10_rms_rhou is not None
                else "n/a"
            )
            cl_ok = case.cl_band[0] <= report.cl_final <= case.cl_band[1]
            cd_ok = case.cd_band[0] <= report.cd_final <= case.cd_band[1]
            phys_pass = bool(cl_ok and cd_ok)
            cd_err_pct = 100.0 * (report.cd_final - case.ref_cd) / max(abs(case.ref_cd), 1e-9)
            lines.append(
                f"  Gate={report.gate_tier} | iters={report.iterations_completed} | "
                f"rms[Rho]={report.final_log10_rms_rho:.2f} | rms[RhoU]={rhou_str} | "
                f"y+={yp_str} | CL={report.cl_final:.4f} (ref {case.ref_cl:.3f}) | "
                f"CD={report.cd_final:.5f} (ref {case.ref_cd:.5f}, {cd_err_pct:+.1f}%) | "
                f"dCL={report.cl_delta_window:.2e} | dCD={report.cd_delta_window:.2e} | "
                f"phys_band={'PASS' if phys_pass else 'FAIL'}"
            )
            if xfoil_ref is not None:
                lines.append(
                    f"  XFoil ref: CL={xfoil_ref['cl']:.4f}, CD={xfoil_ref['cd']:.5f}, "
                    f"top_xtr={xfoil_ref['top_xtr']:.3f}"
                )
            case_entry.update(
                {
                    "gate_tier": report.gate_tier,
                    "final_log10_rms_rho": report.final_log10_rms_rho,
                    "final_log10_rms_rhou": report.final_log10_rms_rhou,
                    "mean_yplus": report.mean_yplus,
                    "cl_final": report.cl_final,
                    "cd_final": report.cd_final,
                    "cl_delta_window": report.cl_delta_window,
                    "cd_delta_window": report.cd_delta_window,
                    "iterations_completed": report.iterations_completed,
                    "physical_band_pass": phys_pass,
                    "cd_rel_err_vs_wt_pct": round(cd_err_pct, 2),
                }
            )
        if reason:
            lines.append(f"  Note: {reason}")
        print("\n".join(lines), flush=True)
        return case_entry

    # Step 2: Execute SU2 cases concurrently (default: 2 workers x 4 OpenMP threads = 8 cores)
    max_workers = max(1, min(int(args.workers), len(prepared)))
    if args.mesh_only or max_workers == 1:
        results_out = [_run_prepared(item) for item in prepared]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            results_out = list(pool.map(_run_prepared, prepared))

    summary_path = args.summary_json
    if summary_path is None and not args.coarse and not args.mesh_only:
        if args.cases.strip().lower() == "naca_ext":
            summary_path = Path("data/validation/su2_naca_ext.json")
        else:
            summary_path = Path("data/validation/su2_day3_parity.json")
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "coarse": bool(args.coarse),
            "mesh_only": bool(args.mesh_only),
            "workers": max_workers,
            "omp_threads": int(args.omp_threads),
            "host_provenance": HostProvenance.capture().model_dump(),
            "cases": results_out,
        }
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved SU2 validation summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
