# 03 — Engineering Directives for Coding Agents (Rubric-Driven Build Rules)

This file translates the **2027 Presidential SI Challenge High School Trailblazer Rubric** into concrete engineering constraints for any AI coding agent building the remaining VeriAero-CEGIS milestones (`eval_quarantine/`, CEGIS retraining, `SU2` finalist audit, `src/veriaero/reporting/`, and `app.py`).

---

## Directive A — Pre-Run Hygiene & Reproducibility
**Rubric Impact:** `Use and Validation of SI Concepts` (`20` pts) · `Process and Learning` (`15` pts)

1. **Commit Before Confirmatory Runs:** Do NOT run `eval_quarantine/` confirmatory ablations or overnight `SU2` audits on a dirty/uncommitted repo. Sync `docs/ai_disclosure_log.csv` and commit `~/VeriAero-CEGIS` so `HostProvenance.git_commit` records the exact SHA of the frozen system (unlike `7ef9841` in `data/stage_b/dev_gate_metrics.json`).
2. **Single-Host Execution Lock:** Execute 100% of confirmatory runs on **`C2-WSL2`** (RTX 3080 10 GB VRAM, pinned CPU workers, `OPENBLAS_NUM_THREADS=1`), persisting full `HostProvenance` JSON metadata in every output file.
3. **Zero Silent Test Relaxation:** Every milestone must pass `pytest -v` cleanly with `0` skipped or weakened assertions.

---

## Directive B — Real CEGIS Retraining Before Locking Stage C
**Rubric Impact:** `SI Solution` (`20` pts, 2nd tie-break) · `Use and Validation` (`20` pts)

1. **Fix the Flat Dev CEGIS Signal:** In `data/stage_b/dev_gate_metrics.json`, the 8-epoch, 32-row smoke CEGIS check left Arctic zero-shot feasibility flat (`12%` → `10%`, `6/50` → `5/50`), even though `8/12` tested designs were falsified. Judges scoring `SI Solution` (`20` pts) will look for evidence that the **CEGIS feedback loop actually hardens Stage C**.
2. **Required Action:**
   - Harvest counterexamples across multiple Dev-OOD scenarios/corners (`AdversarialCornerFalsifier`).
   - Run a genuine 1–2 round balanced CEGIS retraining pass (`StageCTrainer.finetune_cegis`) with proper replay mixing so Stage C doesn't catastrophically forget nominal/allied modes.
   - Verify measurable pre- vs. post-CEGIS improvement on **Dev-OOD** scenarios *before* freezing `stage_c` for `eval_quarantine/`.

---

## Directive C — `eval_quarantine/` Confirmatory 5-Arm Ablation (`n = 12`) & Stats
**Rubric Impact:** `Use and Validation` (`20` pts) + `Research Supporting Novelty` (`15` pts, 1st tie-break) + `SI Solution` (`20` pts, 2nd tie-break) = **`55 / 100` pts**

1. **Strict Quarantine Firewall:**
   - All held-out confirmatory harnesses, scenario definitions (`n = 12` confirmatory + `100`-scenario $P_{\text{ops}}$ + `SU2` finalist audit + stats) MUST live in `eval_quarantine/`.
   - Nothing inside `src/` may EVER import from `eval_quarantine/` (verified by `tests/test_quarantine_firewall.py`).
   - Never tune Stage C weights, CFG `(w, alpha)`, or Stage B hyperparameters after running `eval_quarantine/` scenarios.
2. **Honest Matched-Budget Baselines (No Strawmen):**
   - Run Arms `1, 2, 3a, 3b, 4` under identical Tier-H1 call budgets (`80–150` calls/scenario) tracked by `BudgetLedger`.
   - Every `UNRESOLVED_NUMERICAL` evaluation (e.g., XFoil non-convergence/timeout or OAS failure) MUST be debited against the arm's `BudgetLedger` and reported separately from `RESOLVED_PASS` and `RESOLVED_VIOLATION`—never hidden or mislabeled as physical violation.
3. **Statistical Rigor (Top-Band Validation):**
   - Compute per-scenario and aggregate Hypervolume (`HV`), feasible count, resolved rate, and BOM diversity across `n = 12` quarantined scenarios (covering PRC/NDAA bans, interior catalog holes, EoL battery DCIR degradation, Arctic cold-soak + gust/headwind combinations).
   - Run paired nonparametric statistical tests (**Wilcoxon signed-rank** and/or **Binomial Sign test**) comparing `Arm 4` vs. `Arm 1`, `Arm 2`, `Arm 3a`, and `Arm 3b`, applying **Holm-Bonferroni** family-wise error correction across pairwise comparisons.
   - Report effect sizes and exact `p`-values honestly—even if `Arm 4` ties or narrowly trails `Arm 3b` on one sub-metric (as seen in Dev OOD `dev_interior_hole_cool_heavy`), analyze *why* transparently.
4. **100-Scenario $P_{\text{ops}}$ & Overnight Tier-H2 `SU2 8.6.0` Finalist Audit:**
   - Run `100`-scenario operational feasibility ($P_{\text{ops}}$) sweep comparing Stage C / Stage B against baselines.
   - Execute `24–36` steady-state `SU2 8.6.0` RANS finalist runs (`MGLEVEL=3` → `MG0`, `51,852`-quad orthogonal C-grid, `y+` gate, `STRICT_PASS` / `LSB_DAMPED_PASS` dual convergence gate) comparing Tier-H1 (`XFoil`) vs. Tier-H2 (`SU2`) airfoil drag/lift residuals on actual Pareto winners.

---

## Directive D — Safety, Security & NASA-STD-7009B Credibility
**Rubric Impact:** `Safety` (`10` pts)

1. **Generate `CredibilityEvidenceCard` for Every Finalist:**
   - Call `CredibilityEvidenceCard.evaluate_placard(...)` from `src/veriaero/contracts/credibility.py` for every Tier-H2 audited finalist design, recording `placard_level` (`GREEN` / `AMBER` / `RED`), `k_max_tilde`, `local_mach`, `min_reynolds`, `flags`, and `VerificationCoverageLedger`.
   - Never strip or suppress `DISCLAIMER_TEXT` or `MANDATORY_SCOPE_LIMIT_TEXT`. Both `app.py` and the PDF must state clearly that NASA-STD-7009B alignment is a self-assessment only and **does not certify airworthiness or guarantee a one-shot physical build**.
2. **Data Security & Ethical Framing:**
   - Ensure zero secrets, API keys, local user paths with PII, or personal emails are committed or rendered in `app.py` / `outputs/`.
   - Frame all defense/NDAA examples strictly around **resilient domestic/allied aerospace supply chains, logistics, inspection, and flight-safety verification**—never kinetic/weaponized targeting.

---

## Directive E — Programmatic Reporting & Publication-Grade Figures (`src/veriaero/reporting/`)
**Rubric Impact:** `Use and Validation` (`20` pts) · `Research Supporting Novelty` (`15` pts) · `SI Solution` (`20` pts)

1. **Zero Hand-Typed Numbers:** Build `src/veriaero/reporting/` so all summary tables, LaTeX/Markdown stats tables, and PDF charts read directly from immutable JSON/Parquet outputs (`dev_gate_metrics.json`, `eval_quarantine` results JSONs, `su2_*.json`).
2. **Readability in a 10-Page `>= 12-pt` PDF:**
   - Render plots at `>= 300 DPI` with large axis/tick/legend fonts (equivalent to `>= 10–12 pt` when placed in the PDF—never tiny microscopic matplotlib defaults).
   - Use colorblind-safe, high-contrast palettes and clear annotations (medians, IQRs / 95% CIs, Holm-Bonferroni significance markers, and `HostProvenance` SHA captions).
   - Keep total exported PNGs compact so the final PDF stays comfortably under **`30 MB`**.

---

## Directive F — Streamlit NDAA Swap Cockpit (`app.py`)
**Rubric Impact:** `Video Quality` (`10` pts) · `SI Solution` (`20` pts)

1. **Built for the `45–60 s` Live Video Demo:**
   - Instant visual clarity at `1920x1080` screen-recording resolution (no cramped scrollbars, no raw JSON dumps on the main canvas).
   - **Core Live Flow:**
     1. Select shock scenario (e.g., *NDAA Section 848 PRC Ban* or *Arctic `-20°C` Cold-Soak + Headwind*) or toggle banned SKUs live.
     2. Click **Synthesize** → run `StageCSampler` in `< 0.5 s` on GPU/CPU, displaying generated valid BOMs, geometry, and Tier-L margins immediately.
     3. Inspect Pareto frontier (`verified_range_km` vs. `domestic_bom_cost_usd` vs. `cold_oei_margin`) + precomputed/live Tier-H1 & Tier-H2 (`SU2`) verification results.
     4. Display the **NASA-STD-7009B `CredibilityEvidenceCard`** (`GREEN`/`AMBER`/`RED` badge + `K_max_tilde` + `5` physical test gates remaining).
2. **Reliability Check Before Recording:** Verify with browser/headless check that `streamlit run app.py` loads with **zero console errors, zero Python tracebacks, and zero missing asset paths**.

---

## Directive G — Authentic Student Ownership & AI Disclosure
**Rubric Impact:** `Process and Learning` (`15` pts) + **Mandatory Eligibility Compliance**

1. **Protect `docs/ai_disclosure_log.csv` Integrity:** Never pre-fill or guess `student_independent_verification` or `defect_caught_by_student`. Always initialize new rows to `NO_STUDENT_RESPONSE_YET` via `scripts/log_ai_disclosure.py append`.
2. **Enforce the `α` Pre-Run Prediction Gate:** Before running the `n = 12` confirmatory ablation or `SU2` finalist sweep, pause and record Jonah's 15-second physics prediction in `docs/student_decisions.md`.
3. **Plain-English AP Intuition:** Keep explanations of CFM (AP Calc BC slope field), voltage sag / thermal runaway (AP Physics C: E&M), beam bending / OEI trim (AP Physics C: Mechanics), and `DisciplineOracle` contracts (AP CS A interfaces) crisp so Jonah can defend every architectural choice live during Regional Q&A.
