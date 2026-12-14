"""Technical Freeze & 2027 Presidential SI Challenge Rubric Compliance Auditor.

Splits automated verification into:
  - `technical_freeze_passed` / `technical_freeze_checks` (strictly enforced now)
  - `post_freeze_pending` (non-blocking Dec 18-23 closeout checklist)

NEVER imports `eval_quarantine` (reads result JSONs strictly by path).
"""

from __future__ import annotations

import ast
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from veriaero.contracts.credibility import DISCLAIMER_TEXT, MANDATORY_SCOPE_LIMIT_TEXT
from veriaero.contracts.types import SolverStatus
from veriaero.reporting.tables import extract_su2_runs, load_json_input

DISCLOSURE_COLUMNS = [
    "date_utc",
    "tool_name_and_version",
    "task_category",
    "exact_scope_of_assistance",
    "student_independent_verification",
    "defect_caught_by_student",
    "git_commit_or_artifact_ref",
]

REQUIRED_FREEZE_ARTIFACTS: dict[str, str] = {
    "cegis_retrain": "data/stage_b/cegis_retrain_metrics.json",
    "confirmatory_ablation": "eval_quarantine/results/confirmatory_5arm_n12.json",
    "p_ops_100": "eval_quarantine/results/p_ops_100.json",
    "confirmatory_stats": "eval_quarantine/results/confirmatory_stats.json",
    "su2_finalist_audit": "eval_quarantine/results/su2_finalist_audit.json",
}

BAD_GIT_COMMITS = {"", "none", "null", "uncommitted", "unknown", "7ef9841"}
VALID_STATUSES = {s.value for s in SolverStatus}

# Build secret/PII regexes without embedding literal matching tokens in source
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_key", re.compile(r"\bsk" + r"-[A-Za-z0-9_-]{20,}")),
    ("github_pat", re.compile(r"\bghp" + r"_[A-Za-z0-9]{20,}")),
    ("github_fine_pat", re.compile(r"\bgithub_pat" + r"_[A-Za-z0-9_]{20,}")),
    ("google_api_key", re.compile(r"\bAIza" + r"[0-9A-Za-z\-_]{20,}")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "personal_email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@(?!science\.doe\.gov\b|example\.(?:com|org)\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+")),
    ("linux_home_path", re.compile(r"/home/[a-zA-Z0-9._-]+/")),
]

_TEXT_SCAN_EXTS = {".py", ".json", ".md", ".tex", ".csv", ".txt", ".html", ".toml"}


def _sha_matches(observed: str, expected: str) -> bool:
    obs = observed.strip().lower()
    exp = expected.strip().lower()
    if not obs or not exp:
        return False
    return obs == exp or obs.startswith(exp) or exp.startswith(obs)


def _check_required_artifacts(root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    loaded: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    invalid: list[str] = []

    for key, rel in REQUIRED_FREEZE_ARTIFACTS.items():
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        try:
            loaded[key] = load_json_input(p)
        except Exception as exc:
            invalid.append(f"{rel} ({exc})")

    passed = not missing and not invalid
    parts = []
    if missing:
        parts.append(f"missing={missing}")
    if invalid:
        parts.append(f"invalid={invalid}")
    details = "All 5 required freeze JSON artifacts present and valid." if passed else "; ".join(parts)
    return (
        {
            "passed": passed,
            "details": details,
            "missing": missing,
            "invalid": invalid,
            "present": sorted(loaded.keys()),
        },
        loaded,
    )


def _check_host_provenance(
    loaded: dict[str, dict[str, Any]],
    expected_git_sha: str | None,
) -> dict[str, Any]:
    if len(loaded) < len(REQUIRED_FREEZE_ARTIFACTS):
        return {
            "passed": False,
            "details": "Cannot verify HostProvenance across all artifacts because >= 1 artifact is missing.",
            "errors": ["missing required artifacts"],
        }

    errors: list[str] = []
    observed: dict[str, dict[str, str]] = {}
    for key, data in loaded.items():
        prov = data.get("host_provenance")
        if not isinstance(prov, dict):
            errors.append(f"{key}: missing host_provenance dict")
            continue
        host_id = str(prov.get("host_id", ""))
        git_commit = str(prov.get("git_commit") or "").strip()
        observed[key] = {"host_id": host_id, "git_commit": git_commit}

        if host_id != "C2-WSL2":
            errors.append(f"{key}: host_id={host_id!r} != 'C2-WSL2'")
        if git_commit.lower() in BAD_GIT_COMMITS or git_commit.startswith("PENDING_"):
            errors.append(f"{key}: invalid/stale git_commit={git_commit!r}")
        elif expected_git_sha is not None and not _sha_matches(git_commit, expected_git_sha):
            errors.append(
                f"{key}: git_commit={git_commit!r} does not match expected {expected_git_sha!r}"
            )

    # Cross-check locked Stage C checkpoint SHA-256 if recorded on multiple artifacts
    cegis_sha = str(loaded["cegis_retrain"].get("final_checkpoint_sha256") or "").strip()
    if cegis_sha:
        for key in ("confirmatory_ablation", "p_ops_100"):
            cfg = loaded[key].get("config") or {}
            ref_sha = str(cfg.get("stage_c_checkpoint_sha256") or "").strip()
            if ref_sha and ref_sha != cegis_sha:
                errors.append(
                    f"{key}: stage_c_checkpoint_sha256 ({ref_sha[:12]}) != cegis ({cegis_sha[:12]})"
                )

    passed = not errors
    details = (
        "All 5 artifacts carry C2-WSL2 HostProvenance with clean committed git_commit."
        if passed
        else "; ".join(errors)
    )
    return {"passed": passed, "details": details, "observed": observed, "errors": errors}


def _check_tristate_budget_accounting(loaded: dict[str, dict[str, Any]]) -> dict[str, Any]:
    errors: list[str] = []

    # 1. Confirmatory n=12 ablation
    abl = loaded.get("confirmatory_ablation")
    if abl is None:
        errors.append("confirmatory_ablation missing")
    else:
        results = abl.get("results") or {}
        if len(results) != 12:
            errors.append(f"confirmatory_ablation n_scenarios={len(results)} != 12")
        for sid, arm_map in results.items():
            if not isinstance(arm_map, dict) or not arm_map:
                errors.append(f"ablation scenario {sid} has empty arm results")
                continue
            for arm_id, ad in arm_map.items():
                if "unresolved_count" not in ad or "h1_calls" not in ad:
                    errors.append(f"{sid}/{arm_id}: missing unresolved_count or h1_calls")
                    continue
                h1_calls = int(ad.get("h1_calls", 0))
                res_cnt = int(ad.get("resolved_count", 0))
                feas_cnt = int(ad.get("feasible_count", 0))
                unres_cnt = int(ad.get("unresolved_count", 0))
                if feas_cnt > res_cnt:
                    errors.append(f"{sid}/{arm_id}: feasible_count ({feas_cnt}) > resolved_count ({res_cnt})")
                if res_cnt + unres_cnt > h1_calls and h1_calls > 0:
                    errors.append(
                        f"{sid}/{arm_id}: resolved ({res_cnt}) + unresolved ({unres_cnt}) > h1_calls ({h1_calls})"
                    )
                ledger_sum = ad.get("ledger_h1_summary")
                if isinstance(ledger_sum, dict):
                    st_h1 = (ledger_sum.get("status_counts") or {}).get("H1") or {}
                    if st_h1:
                        tot_st = sum(int(st_h1.get(k, 0)) for k in VALID_STATUSES)
                        if tot_st != int(ledger_sum.get("total_calls", tot_st)):
                            errors.append(f"{sid}/{arm_id}: ledger_h1_summary status sum != total_calls")

    # 2. 100-scenario P_ops
    pops = loaded.get("p_ops_100")
    if pops is None:
        errors.append("p_ops_100 missing")
    else:
        cfg_n = int((pops.get("config") or {}).get("n_scenarios", -1))
        if cfg_n != 100:
            errors.append(f"p_ops_100 config.n_scenarios={cfg_n} != 100")
        per_scen = pops.get("per_scenario")
        if isinstance(per_scen, list) and len(per_scen) != 100:
            errors.append(f"p_ops_100 len(per_scenario)={len(per_scen)} != 100")
        summary_by_arm = pops.get("summary_by_arm") or {}
        if not summary_by_arm:
            errors.append("p_ops_100 missing summary_by_arm")
        for arm_id, ps in summary_by_arm.items():
            for fld in ("h1_total_calls", "h1_resolved_pass", "h1_resolved_violation", "h1_unresolved_numerical"):
                if fld not in ps:
                    errors.append(f"p_ops_100/{arm_id}: missing {fld}")
            tot = int(ps.get("h1_total_calls", 0))
            parts = (
                int(ps.get("h1_resolved_pass", 0))
                + int(ps.get("h1_resolved_violation", 0))
                + int(ps.get("h1_unresolved_numerical", 0))
            )
            if tot > 0 and parts != tot:
                errors.append(f"p_ops_100/{arm_id}: tri-state sum ({parts}) != h1_total_calls ({tot})")

    # 3. SU2 24-36 finalist runs
    su2 = loaded.get("su2_finalist_audit")
    if su2 is None:
        errors.append("su2_finalist_audit missing")
    else:
        runs = extract_su2_runs(su2)
        n_runs = len(runs)
        if not (24 <= n_runs <= 36):
            errors.append(f"su2_finalist_audit run count={n_runs} outside [24, 36]")
        for i, r in enumerate(runs):
            st = str(r.get("status") or r.get("su2_status") or "")
            if st not in VALID_STATUSES:
                errors.append(f"su2 run[{i}] invalid tri-state status={st!r}")

    passed = not errors
    details = (
        "Tri-state BudgetLedger accounting verified across n=12 ablation, n=100 P_ops, and 24-36 SU2 runs."
        if passed
        else "; ".join(errors[:8])
    )
    return {"passed": passed, "details": details, "errors": errors}


def _check_credibility_cards(loaded: dict[str, dict[str, Any]]) -> dict[str, Any]:
    su2 = loaded.get("su2_finalist_audit")
    if su2 is None:
        return {
            "passed": False,
            "details": "su2_finalist_audit missing; cannot verify CredibilityEvidenceCards.",
            "errors": ["su2_finalist_audit missing"],
        }

    runs = extract_su2_runs(su2)
    top_cards = su2.get("credibility_cards")
    cards: list[dict[str, Any]] = []
    errors: list[str] = []

    if runs:
        for i, r in enumerate(runs):
            c = r.get("credibility_card")
            if isinstance(c, dict):
                cards.append(c)
            elif isinstance(top_cards, list) and i < len(top_cards) and isinstance(top_cards[i], dict):
                cards.append(top_cards[i])
            else:
                errors.append(f"su2 run[{i}] ({r.get('design_id', 'unknown')}) missing credibility_card")

    if not cards and isinstance(top_cards, list):
        cards = [c for c in top_cards if isinstance(c, dict)]

    if not cards:
        errors.append("Zero CredibilityEvidenceCard records found in su2_finalist_audit.json")

    for i, card in enumerate(cards):
        cid = card.get("design_id", f"card_{i}")
        lvl = card.get("placard_level")
        if lvl not in ("GREEN", "AMBER", "RED"):
            errors.append(f"{cid}: invalid placard_level={lvl!r}")
        disc = str(card.get("disclaimer", ""))
        if DISCLAIMER_TEXT not in disc and "Does NOT constitute NASA certification" not in disc:
            errors.append(f"{cid}: missing NASA-STD-7009B non-certification disclaimer")
        scope = str(card.get("mandatory_scope_limit", ""))
        if MANDATORY_SCOPE_LIMIT_TEXT not in scope and "airworthiness certification" not in scope:
            errors.append(f"{cid}: missing mandatory_scope_limit text")
        ledger = card.get("coverage_ledger") or {}
        gates = ledger.get("mandatory_physical_gates_remaining") or []
        if len(gates) < 5:
            errors.append(f"{cid}: mandatory_physical_gates_remaining has {len(gates)} < 5 gates")

    passed = not errors
    details = (
        f"Verified {len(cards)} CredibilityEvidenceCard placards with disclaimer & scope limits intact."
        if passed
        else "; ".join(errors[:8])
    )
    return {"passed": passed, "details": details, "n_cards": len(cards), "errors": errors}


def _check_quarantine_ast_firewall(root: Path) -> dict[str, Any]:
    src_root = root / "src"
    if not src_root.is_dir():
        return {"passed": False, "details": "Missing src/ directory", "violations": ["missing src"]}

    violations: list[str] = []
    kernel_dirs = {
        (src_root / "veriaero" / "stage_c").resolve(),
        (src_root / "veriaero" / "stage_b").resolve(),
        (src_root / "veriaero" / "baselines").resolve(),
    }

    for py_path in sorted(src_root.rglob("*.py")):
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except SyntaxError as exc:
            violations.append(f"{py_path}: syntax error {exc}")
            continue

        resolved = py_path.resolve()
        in_kernel = any(kdir == resolved or kdir in resolved.parents for kdir in kernel_dirs)
        forbidden_kernel = ("veriaero.physics", "veriaero.solvers", "eval_quarantine")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "eval_quarantine" or name.startswith("eval_quarantine."):
                        violations.append(f"{py_path.relative_to(root)}:{node.lineno} imports {name}")
                    elif in_kernel and any(name == p or name.startswith(p + ".") for p in forbidden_kernel):
                        violations.append(f"{py_path.relative_to(root)}:{node.lineno} kernel imports {name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "eval_quarantine" or mod.startswith("eval_quarantine."):
                    violations.append(f"{py_path.relative_to(root)}:{node.lineno} imports from {mod}")
                elif in_kernel and any(mod == p or mod.startswith(p + ".") for p in forbidden_kernel):
                    violations.append(f"{py_path.relative_to(root)}:{node.lineno} kernel imports from {mod}")

    passed = not violations
    details = (
        "AST firewall clean: zero eval_quarantine imports in src/ and zero physics/solver imports in stage_c/stage_b/baselines."
        if passed
        else "; ".join(violations[:8])
    )
    return {"passed": passed, "details": details, "violations": violations}


def _check_ai_disclosure_log(root: Path) -> tuple[dict[str, Any], int]:
    log_path = root / "docs" / "ai_disclosure_log.csv"
    if not log_path.is_file():
        return (
            {
                "passed": False,
                "details": "Missing docs/ai_disclosure_log.csv",
                "n_rows": 0,
                "pending_student_rows": 0,
            },
            0,
        )

    errors: list[str] = []
    pending_rows = 0
    rows: list[dict[str, str]] = []
    try:
        with log_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != DISCLOSURE_COLUMNS:
                errors.append(f"Unexpected CSV header: {reader.fieldnames} != {DISCLOSURE_COLUMNS}")
            else:
                for idx, row in enumerate(reader, 1):
                    rows.append(row)
                    if None in row:
                        errors.append(f"Row {idx}: unescaped extra columns")
                        continue
                    for req in ("date_utc", "tool_name_and_version", "task_category", "exact_scope_of_assistance"):
                        if not (row.get(req) or "").strip():
                            errors.append(f"Row {idx}: empty required field '{req}'")
                    sv = (row.get("student_independent_verification") or "").strip()
                    dc = (row.get("defect_caught_by_student") or "").strip()
                    for field_name, val in (("student_independent_verification", sv), ("defect_caught_by_student", dc)):
                        if not val or val.startswith("PENDING_") or val.startswith("<STUDENT:"):
                            errors.append(f"Row {idx}: invalid/placeholder {field_name}={val!r}")
                    if sv == "NO_STUDENT_RESPONSE_YET" or dc == "NO_STUDENT_RESPONSE_YET":
                        pending_rows += 1
    except Exception as exc:
        errors.append(f"Failed parsing CSV: {exc}")

    if not rows and not errors:
        errors.append("Disclosure log has 0 data rows")

    passed = not errors
    details = (
        f"7-column schema valid across {len(rows)} row(s) ({pending_rows} pending student review via NO_STUDENT_RESPONSE_YET)."
        if passed
        else "; ".join(errors[:8])
    )
    return (
        {
            "passed": passed,
            "details": details,
            "n_rows": len(rows),
            "pending_student_rows": pending_rows,
            "errors": errors,
        },
        pending_rows,
    )


def _check_pii_and_secrets(root: Path) -> dict[str, Any]:
    scan_targets: list[Path] = []
    for rel_dir in ("src/veriaero/reporting", "outputs", "docs/freeze_tables"):
        d = root / rel_dir
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in _TEXT_SCAN_EXTS:
                    if p.stat().st_size <= 2_000_000:
                        scan_targets.append(p)
    app_py = root / "app.py"
    if app_py.is_file():
        scan_targets.append(app_py)

    findings: list[str] = []
    for p in sorted(scan_targets):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat_name, pat in _SECRET_PATTERNS:
            if pat.search(txt):
                rel = p.relative_to(root)
                findings.append(f"{rel}: matched {pat_name}")

    passed = not findings
    details = (
        f"Scanned {len(scan_targets)} file(s) in reporting/outputs/freeze_tables/app.py: zero secrets or PII leaked."
        if passed
        else "; ".join(findings[:8])
    )
    return {"passed": passed, "details": details, "scanned_files": len(scan_targets), "findings": findings}


def run_compliance_audit(
    repo_root: Path | str,
    expected_git_sha: str | None = None,
    schema_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run the split Technical Freeze + Post-Freeze compliance audit against `grading/rubric_schema.json`."""
    root = Path(repo_root).resolve()
    rubric_file = Path(schema_path) if schema_path is not None else (root / "grading" / "rubric_schema.json")
    if not rubric_file.is_file():
        raise FileNotFoundError(f"Rubric schema not found: {rubric_file}")
    rubric = json.loads(rubric_file.read_text(encoding="utf-8"))

    artifacts_chk, loaded = _check_required_artifacts(root)
    prov_chk = _check_host_provenance(loaded, expected_git_sha=expected_git_sha)
    budget_chk = _check_tristate_budget_accounting(loaded)
    cred_chk = _check_credibility_cards(loaded)
    firewall_chk = _check_quarantine_ast_firewall(root)
    disclosure_chk, pending_student_rows = _check_ai_disclosure_log(root)
    pii_chk = _check_pii_and_secrets(root)

    checks: dict[str, dict[str, Any]] = {
        "required_artifacts_present": artifacts_chk,
        "host_provenance_valid": prov_chk,
        "tristate_budget_accounting": budget_chk,
        "credibility_cards_intact": cred_chk,
        "quarantine_ast_firewall": firewall_chk,
        "ai_disclosure_log_integrity": disclosure_chk,
        "pii_and_secrets_scan": pii_chk,
    }
    technical_freeze_passed = all(bool(c["passed"]) for c in checks.values())

    post_freeze_pending: list[str] = []
    if pending_student_rows > 0:
        post_freeze_pending.append(
            f"Complete {pending_student_rows} pending row(s) in docs/ai_disclosure_log.csv via "
            "`python scripts/log_ai_disclosure.py verify` and pass `status --strict`."
        )
    if not (root / "app.py").is_file():
        post_freeze_pending.append("Build and browser-verify Streamlit NDAA Swap Cockpit (`app.py`).")
    post_freeze_pending.extend(
        [
            "Compile 10-page Trailblazer PDF (1 Title Page + <= 10 body pages, >= 12-pt font, <= 30 MB) covering all 9 required sections.",
            "Record and verify <= 4:00 (target 3:50) public no-password demonstration video (tested in incognito).",
            "Complete ORISE team registration (by Dec 18, 5:00 p.m. ET) and upload signed Youth/Adult Consent forms before Dec 23, 5:00 p.m. ET.",
        ]
    )

    return {
        "schema_version": "1.0.0",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_name": root.name,
        "rubric_total_points": int(rubric.get("total_points", 100)),
        "technical_freeze_passed": technical_freeze_passed,
        "technical_freeze_checks": checks,
        "post_freeze_pending": post_freeze_pending,
        "summary": {
            "checks_passed": sum(1 for c in checks.values() if c["passed"]),
            "checks_total": len(checks),
            "pending_student_disclosure_rows": pending_student_rows,
        },
    }
