"""CLI runner for VeriAero-CEGIS v3.2 Technical Freeze tables, figures, and compliance audit.

Points to `data/stage_b/cegis_retrain_metrics.json` and `eval_quarantine/results/*.json`
by file path so `src/veriaero/reporting/` never imports `eval_quarantine`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from veriaero.reporting.compliance import run_compliance_audit  # noqa: E402
from veriaero.reporting.figures import render_freeze_figures  # noqa: E402
from veriaero.reporting.tables import build_freeze_tables  # noqa: E402


def _resolve(root: Path, p: Path) -> Path:
    return p if p.is_absolute() else (root / p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate VeriAero-CEGIS Technical Freeze tables, 300-DPI figures, and compliance audit."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--cegis-json", type=Path, default=Path("data/stage_b/cegis_retrain_metrics.json"))
    parser.add_argument("--ablation-json", type=Path, default=Path("eval_quarantine/results/confirmatory_5arm_n12.json"))
    parser.add_argument("--pops-json", type=Path, default=Path("eval_quarantine/results/p_ops_100.json"))
    parser.add_argument("--stats-json", type=Path, default=Path("eval_quarantine/results/confirmatory_stats.json"))
    parser.add_argument("--su2-json", type=Path, default=Path("eval_quarantine/results/su2_finalist_audit.json"))
    parser.add_argument("--tables-dir", type=Path, default=Path("docs/freeze_tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--expected-git-sha", type=str, default=None)
    parser.add_argument("--strict-freeze", action="store_true", help="Exit 1 if technical_freeze_passed is False.")
    parser.add_argument("--skip-tables", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args(argv)

    root = args.repo_root.resolve()
    cegis_path = _resolve(root, args.cegis_json)
    ablation_path = _resolve(root, args.ablation_json)
    pops_path = _resolve(root, args.pops_json)
    stats_path = _resolve(root, args.stats_json)
    su2_path = _resolve(root, args.su2_json)
    tables_dir = _resolve(root, args.tables_dir)
    figures_dir = _resolve(root, args.figures_dir)

    required_paths = [cegis_path, ablation_path, pops_path, stats_path, su2_path]
    all_exist = all(p.is_file() for p in required_paths)

    if all_exist:
        if not args.skip_tables:
            table_outputs = build_freeze_tables(
                cegis_json_path=cegis_path,
                ablation_json_path=ablation_path,
                pops_json_path=pops_path,
                stats_json_path=stats_path,
                su2_json_path=su2_path,
                out_dir=tables_dir,
            )
            print("Generated freeze tables:", {k: str(v) for k, v in table_outputs.items()})
        if not args.skip_figures:
            fig_outputs = render_freeze_figures(
                cegis_data=cegis_path,
                ablation_data=ablation_path,
                pops_data=pops_path,
                stats_data=stats_path,
                su2_data=su2_path,
                out_dir=figures_dir,
                dpi=args.dpi,
            )
            print("Generated freeze figures:", [str(p) for p in fig_outputs])
    else:
        missing = [str(p) for p in required_paths if not p.is_file()]
        print(f"Skipping table/figure generation; missing artifacts: {missing}", file=sys.stderr)

    audit: dict[str, Any] = run_compliance_audit(
        repo_root=root,
        expected_git_sha=args.expected_git_sha,
    )
    tables_dir.mkdir(parents=True, exist_ok=True)
    audit_path = tables_dir / "compliance_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(
        f"Compliance audit saved to {audit_path}: "
        f"technical_freeze_passed={audit['technical_freeze_passed']} "
        f"({audit['summary']['checks_passed']}/{audit['summary']['checks_total']} checks passed)"
    )
    for name, chk in audit["technical_freeze_checks"].items():
        status = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{status}] {name}: {chk['details']}")

    if args.strict_freeze and not audit["technical_freeze_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
