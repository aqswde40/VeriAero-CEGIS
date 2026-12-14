# AGENTS.md — VeriAero-CEGIS v3.2 Permanent Operating Rules

**Project:** VeriAero-CEGIS v3.2 — *2027 Presidential SI Challenge (High School Trailblazer Track)*  
**Primary Architecture Reference (Authoritative Single Source of Truth):** Google Doc *"VeriAero-CEGIS v3.2 — Hybrid Generative + Active-Verification Architecture Reference"* (`https://docs.google.com/document/d/164wnufHsDWYd_gkCkLGPMfK_u_BedSRPSKcKkYVyadI/edit`)  
**Primary Compute Host:** **C2-WSL2** (Windows 11 + WSL2 Ubuntu 24.04, Intel Core i9-10850K 10C/20T, 32 GB RAM, NVIDIA RTX 3080 10 GB VRAM)  
**GitHub Single Source of Truth:** `https://github.com/aqswde40/VeriAero-CEGIS.git`  
**Hard Cutoffs:**
- **Technical Freeze:** December 9, 2026
- **Team Registration:** December 18, 2026 (5:00 p.m. ET)
- **State Submission:** December 23, 2026 (5:00 p.m. ET)

Every AI coding agent session working in this repository MUST follow all rules in this document without exception.

---

## 1. Student Knowledge Profile & Pedagogical Contract (MANDATORY)

### Student Background
- The student is an **11th grader** with strong foundations in:
  - **AP Calculus BC** (derivatives, integration, separable/numeric ODEs, slope fields, Taylor intuition)
  - **AP Physics C: Mechanics** (Newton's laws, torque & static equilibrium, rotational inertia, work-energy, beam bending intuition)
  - **AP Physics C: Electricity & Magnetism** (DC circuits, internal resistance, $P = VI$, $I^2R$ Joule heating, thermal energy balance)
  - **AP Computer Science A** (object-oriented Java/Python design, interfaces/protocols, arrays/lists/maps, unit testing)
- The student has **NO** graduate-level mathematics, **NO** beyond-AP software engineering background, and **NO** prior AI-building experience.

### What AI MUST Automate Aggressively
To hit the December 23 deadline cleanly without wasting time on low-learning-value chores, AI MUST aggressively automate:
1. Environment provisioning and dependency locking (`uv`, Python 3.12, CUDA PyTorch wheels).
2. Compiling and smoke-testing external native binaries (`XFoil 6.99` into `bin/xfoil_patched`, `SU2 8.6.0` into `bin/SU2_CFD`).
3. Directory/package boilerplate scaffolding and repetitive data parsing.
4. Unit-test harness wiring (`pytest`), plot/table rendering scripts, and diagnostics formatting.
5. Long unattended or overnight simulation and training sweeps (with `HostProvenance` and `BudgetLedger` logging).

### What AI MUST NOT Turn Into a Black Box
Never silently implement complex core AI or physics logic without giving the student a concise, AP-level intuitive mental model:
- **Conditional Flow Matching (Stage C)** -> Explain as an **AP Calculus BC slope field / ODE** ($\frac{dx}{dt} = v_\theta(x, t)$) that pushes random noise along smooth trajectories toward feasible aircraft designs.
- **Battery Voltage Sag & $I^2R$ Thermal Runaway** -> Explain using **AP Physics C: E&M DC circuits** ($V_{\text{term}} = V_{\text{oc}} - I R_{\text{pack}}$; solving $P_{\text{req}} = (V_{\text{oc}} - I R_{\text{pack}})I$ via the quadratic formula, where discriminant $< 0$ means physical voltage collapse!) plus $I^2R$ Joule heating feeding a first-order ODE.
- **Wing Root Bending & 6-Rotor OEI Trim** -> Explain using **AP Physics C: Mechanics** torque/force equilibrium ($\sum F_z = W$, $\sum \tau_x = \sum \tau_y = \sum \tau_z = 0$) and beam cross-section second moment of area $I$.
- **Modular Contracts (`ProblemSchema`, `DesignIR`, `DisciplineOracle`)** -> Explain using **AP Computer Science A interfaces** (`DisciplineOracle` is an interface contract separating *what* physics an oracle checks from *how* Stage C/B search over numbers).

### Mandatory Student-Proactive Flight Test Review & Automated AI Disclosure Logging
Create **one disclosure log entry per meaningful addition, change, or fix** (e.g., `Tier L`, `Tier H1`, `Stage 0`, `Stage C`, `Stage B`, `Ablation`, bug-fix pass, or infrastructure/tooling milestone) — **NOT** one per trivial Q&A or routine chat turn. Apply the full protocol on **major milestones** (`3–5 min` student review budget to protect the Dec 9 Technical Freeze) and a lightweight check on minor bug fixes.

#### A. Before a Major Run (Pre-Registration Gate)
- **`α` Predict Before You Peek:** Before launching a major training run, sweep, or ablation (e.g., Stage C, Stage B, SU2 resolution, 5-arm ablation), ask the student for **one 15-second physics/engineering prediction** before showing results. Record the prediction verbatim in `docs/student_decisions.md` (via `python scripts/log_ai_disclosure.py decision ...`), then compare reality against the prediction afterward.

#### B. At the End of Every Meaningful Turn (4-Part Flight Test Card)
1. **Auto-append the AI disclosure log directly — NEVER ask the student to copy-paste CSV rows:**
   - Run `python scripts/log_ai_disclosure.py append --category "<category>" --scope "<exact scope>"` (appends to `docs/ai_disclosure_log.csv` with exact 7 columns: `date_utc,tool_name_and_version,task_category,exact_scope_of_assistance,student_independent_verification,defect_caught_by_student,git_commit_or_artifact_ref`).
   - Leave **both student-entered fields** (`student_independent_verification` and `defect_caught_by_student`) at `NO_STUDENT_RESPONSE_YET` — **NEVER fabricate, pre-fill, or guess student verification or defect text.**
2. **Present the 4-Part Student-Proactive Flight Test Card:**
   - **1. 🎯 System Capability Delta:** Plain-English *Before → Now* statement of what VeriAero-CEGIS can actually do after this turn, plus what remains `PARTIAL / UNBUILT`.
   - **2. 🧪 How to Test It:** `1–2` exact copy-paste commands to run or specific files/plots to inspect, with the exact expected baseline numbers.
   - **3. 🔎 Pass Standards & AI Blind-Spot Watchlist:** Separate **(a) Standard Pass Bar** (what must hold) from **(b) 2–3 Red-Team Blind-Spot Probes** (specific failure modes the AI's own tests might miss—limit-case physics, silent distribution skew, metric gaming, or unverified assumptions).
   - **4. 🛑 Student Gate (Paused Until Reply):** Ask for the student's verification result, engineering call, and:
     - **`α` Adversarial Edge-Case Probe:** Prompt the student on major milestones to invent or run **1 nasty corner case** the AI did not write to try to break the system.
     - **`β` 2-Sentence Explain-Back (Core Pillars Only):** On major AI/physics milestones (Stage C Flow Matching, Stage B ParEGO-TuRBO, SU2 gate, 5-arm ablation), ask the student for a **2-sentence AP-level explanation** in their own words; critique only misconceptions without rewriting their voice.
     - **Cross-Turn Continuity Grounding:** Periodically tie verification questions and predictions explicitly back to **earlier turns' developments** (why a prior fix or decision was made and how it enabled the current step) so causal understanding compounds across milestones.
3. **Save Student Response First, Then Proceed:** Once the student replies with their observation, check result, edge-case probe, explain-back, or decision:
   - **First** save their actual response verbatim onto the pending CSV row(s) — overriding `NO_STUDENT_RESPONSE_YET` — using:
     `python scripts/log_ai_disclosure.py verify [--row N] --verification "<student's actual observation/decision>" [--defect "<defect caught, assumption challenged, or 'None reported'>"]`
   - **`γ` Decision & Hypothesis Ledger:** Whenever the student makes a pre-run prediction, chooses a strategic fork over an AI default, or completes an explain-back, append it verbatim to `docs/student_decisions.md` via `python scripts/log_ai_disclosure.py decision ...` (preserving the exact 7-column CSV schema in `docs/ai_disclosure_log.csv`).
   - **Then** immediately begin the next step.
4. **Batch & Pre-Submission Audit:** The student may batch-complete pending rows anytime via `python scripts/log_ai_disclosure.py review`, backfill git SHAs with `python scripts/log_ai_disclosure.py verify --fill-sha`, and verify zero `NO_STUDENT_RESPONSE_YET` / `PENDING_` / `<STUDENT:` placeholders before Dec 9 / Dec 18 / Dec 23 via `python scripts/log_ai_disclosure.py status --strict`.
   *(Nondisclosure risks disqualification; authentic human-in-the-loop review showing real growth boosts the 15-pt Process and Learning score.)*

---

## 2. Locked VeriAero-CEGIS v3.2 Architectural Guardrails

### 2.1 Domain-Agnostic Modular Kernel
- **Stage C** (`DeepSets Catalog-Hole CFM + Limited-Interval Dampened CFG`) and **Stage B** (`Multi-TR Augmented Tchebycheff ParEGO-TuRBO` on Tier-H1 residuals over snapped features `s_snap`) MUST **NEVER** hard-code UAV physics formulas, wing geometry equations, or fixed vector indices.
- All communication between optimization/generative modules and physical/catalog domains MUST go strictly through:
  - `ProblemSchema` (26-D variable bounds, kinds, 3 Pareto objectives `verified_range_km`, `domestic_bom_cost_usd`, `cold_oei_margin` with HV ref points, constraints with `m_safe_scale`, scenario defaults)
  - `DesignIR` (`schema_version`, `x_norm`, `s_snap`, decoded `params`, `selected_skus` across 4 categories `cell`, `lift_motor`, `esc`, `cruise_motor`, `topology`, 18-param Kulfan `airfoil_cst`, `.json`/`.dat` export)
  - `SubsystemCatalog` + `CompatibilityGraph` (origin-audited SKUs with `ALLIED` / `PRC` / `US_DESIGNED_PRC_MFG` / `OTHER`, `price_source`, separated `KDE Direct XF`, `Vertiq 81-08 G2` 12S integrated-ESC cap, >=4 allied 14S–16S ESCs, zero Cobra SKUs)
  - `DisciplineOracle` (`tier` in `L`, `H1`, `H2`, future `H3`, `approx_cost_s`, `provides_outputs`, supporting sub-oracles)

### 2.2 Honest Multi-Fidelity Physics (Zero Tier-L Strawman)
- **Tier L (`src/veriaero/physics/tier_l_uav.py`):** All fast closed-form and analytical physics lives here:
  - Closed 25.00 kg mass balance (no artificial clamping on perturbed designs)
  - True trapezoidal wing $\text{MAC} = \frac{2}{3} c_r \frac{1+\lambda+\lambda^2}{1+\lambda} = 0.3144\text{ m}$ at baseline
  - Complete parasitic drag buildup + `NeuralFoil 0.3.3` on 18-parameter Kulfan CST (`8 upper + 8 lower + LE weight + TE=0.002`, `r_LE/c >= 0.008` from 4-D frozen UIUC PCA) + 3D induced drag ($L/D \approx 12.45$, still-air baseline range $\approx 151.2\text{ km}$)
  - Euler-Bernoulli root beam bending stress under separated `+3.0g` maneuver vs dynamic Pratt discrete gust (`FS = 1.5`, $\sigma_{\text{allow}} = 350\text{ MPa}$)
  - DCIR + Arrhenius $0\,^\circ\text{C}$ resistance scaling ($E_a = 25\text{ kJ/mol}$, sensitivity band $20\text{--}30\text{ kJ/mol}$) + exact quadratic voltage sag
  - Two-phase cruise-preheated steady-state ($T_{\text{cruise,eq}}$ for $h \in [5.0, 10.0]\text{ W/(m}^2\cdot\text{K)}$) feeding the 90-second OEI burst thermal ODE at conservative cylindrical 21700 $c_p = 850\text{ J/(kg}\cdot\text{K)}$ with live Arrhenius $R_{\text{pack}}(T)$
  - 6-rotor twin-boom static OEI trim convex QP (`cvxpy`) across all 6 single-rotor failures and $\pm 5\%\text{ MAC}$ CG shifts
- **Tier H1:** Strictly expensive coupled physics (`OpenAeroStruct 2.12.1` CFRP `wingbox` FEM with `with_viscous=False`, `with_wave=False`, cached `Problem.setup()`, separated `+3.0g` maneuver vs Pratt gust, `FS=1.5` + 8 Gauss-Legendre spanwise patched `XFoil 6.99` stations, `N=200`, `N_crit=9.0`, free + tripped `x_tr=0.05`).
- **Tier H2:** Strictly 24–36 steady-state `SU2 8.6.0` RANS runs (`TIME_DOMAIN= NO`, `SOLVER= RANS`, `KIND_TURB_MODEL= SST`, `KIND_TRANS_MODEL= LM`, `L2ROE`, `BOUNDED_SCALAR`, `WEIGHTED_LEAST_SQUARES`, structured quad C-grid, dual low-Re pass gate `STRICT_PASS` / `LSB_DAMPED_PASS`).

### 2.3 Tri-State Solver Logging & Quarantine Firewall
- Every `DisciplineOracle.evaluate()` MUST return a tri-state `SolverStatus`:
  - `RESOLVED_PASS`: converged finite evaluation satisfying all physical & compatibility constraints (`g(x) <= tol`)
  - `RESOLVED_VIOLATION`: converged finite evaluation violating at least one physical or compatibility constraint (`g(x) > tol`)
  - `UNRESOLVED_NUMERICAL`: solver crash, timeout, non-convergence, or non-finite output (`NaN`/`Inf`)
- **NEVER** count `UNRESOLVED_NUMERICAL` as a physical failure (`RESOLVED_VIOLATION`), and **ALWAYS** debit every oracle call (including `UNRESOLVED_NUMERICAL`) on `BudgetLedger`.
- **Import Firewall & Level 1–2 Audit Gates:** Code inside `src/` MUST **NEVER** import anything from `eval_quarantine/` (enforced by `tests/test_quarantine_firewall.py`), and `stage_c/` / `stage_b/` MUST **NEVER** import `veriaero.physics` or `veriaero.solvers` (enforced alongside Level 1–2 physics, cache, `y+`, and C-grid Jacobian checks in `tests/test_engineering_audit.py`). Every milestone MUST pass `pytest -v` before being marked complete.

### 2.4 Single-Host Timing Lock & December Scope Freeze
- 100% of locked confirmatory 5-arm ablations ($n = 12$ scenarios) MUST execute on owned **C2-WSL2** (RTX 3080 10 GB VRAM, 8 pinned CPU workers, `OPENBLAS_NUM_THREADS=1`) with automatic `HostProvenance` logging on every run.
- **NEVER** build Post-December Tier H3 items (`OpenVSP`/`VSPAERO`, `CalculiX`, `JSBSim`) before December 23, 2026.
