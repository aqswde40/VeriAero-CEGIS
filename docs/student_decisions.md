# VeriAero-CEGIS v3.2 — Student Decision, Hypothesis & Explain-Back Ledger

Companion ledger to `docs/ai_disclosure_log.csv` (keeps the 7-column CSV schema intact for automated audits).
Records **authentic student-authored** pre-run predictions (`α`), adversarial edge-case findings (`α`), 2-sentence AP-level explain-backs (`β`), and strategic decisions (`γ`).

> **Rule:** Never fabricate or rewrite student voice. Append entries via `python scripts/log_ai_disclosure.py decision ...`.

---

## Verified Historical Entries (Seeded from `docs/ai_disclosure_log.csv`)

### 2026-11-26 — Tier-L Coupled Physics Discovery *(Ref: CSV Row 1, `3b68862`)*
- **Student Observation:** Ran `explore_tier_l.py` multiple times and found that subsystems are tightly coupled—worsening one component stresses others, and raising battery voltage to curb overheating triggers motor incompatibilities.

### 2026-11-26 — Challenged Tier-L Over-Prediction Assumption *(Ref: CSV Row 4, `efe47e3`)*
- **Student Hypothesis / Decision:** Challenged the assumption that Tier-L always over-predicts Tier-H1 stress/CDi; hypothesized that high taper ratio or positive tip twist creates torsional stress / outboard loading where Tier-L could underestimate Tier-H1; directed multi-parameter sweep plots (taper, twist, etc.) to expose crossover regimes.

### 2026-11-26 — Caught Tier-H1 Oswald Efficiency > 1.0 Anomaly *(Ref: CSV Row 5, `3358f8c`)*
- **Student Defect Catch & Decision:** Caught that Tier-H1 effective Oswald efficiency exceeded `1.0` in Graphs 1A and 1B, requested root-cause analysis (which drove the `num_y=29` spanwise mesh refinement in Turn 6), and approved advancing to production SU2 validation and Stage 0.

---

## Live Decisions, Predictions & Explain-Backs

### 2026-12-02 — Adopted Student-Proactive Flight Test Review System *(Ref: `AGENTS.md`)*
- **Decision:** Upgraded review workflow from passive 5-bullet recaps to the 4-Part Flight Test Card + all four ownership upgrades (`α` Predict Before You Peek, `α` Adversarial Edge-Case Probing, `β` 2-Sentence Explain-Back, `γ` Decision Ledger) + periodic cross-turn continuity grounding + concise Notion Cockpit Operational Manual.
- **Why (Student Goal):** Ensure genuine, verifiable student engineering agency and deep causal continuity across turns for the Presidential SI Challenge.

### 2026-12-02 — Tier-H2 SU2 Low-Re Fix Scope & Pre-Run Drag Prediction *(Ref: `158436a`)*
- **Pre-Run Prediction (`α`):** I'd definitely predict that E387's coef. drag decreases more that 0012's. Given that E387 exceeded windtunnel testing by 2.8x, introducing fixes will dramatically lower it while likely making only small changes to 0012 given that it was given code STRICT_PASS last time.
- **Student Decision (`γ`):** Chose Option B (fix Tier-H2 SU2 E387 first and make Tier-H2 more accurate in low-Re conditions), raised time-box cap to 90 minutes, and directed testing all 3 airfoils (E387, NACA 0012, SD7062) plus a 4th or 5th benchmark airfoil if wind-tunnel data is available online and time remains.
- **Why / Continuity Link:** Continues from Row 6 production SU2 parity where E387 failed (UNRESOLVED_NUMERICAL, CD=0.0388 vs ~0.013) and NACA 0012 triggered an apparent STRICT_PASS (CD=0.01258).

### 2026-12-06 — Stage 0 Forensic Fix, Multi-Metric ESC Snapping & Rebalance *(Ref: `uncommitted`)*
- **Pre-Run Prediction (`α`):** I think the fraction will decrease because although we've increased the range of allowed configs (e.g. batt_mass_frac), the addition of payload and headwind fields will create a more demanding selection. Likewise, I'd expect the median range to decrease with the varying payload and headwinds.
- **Student Decision (`γ`):** Q1: tie_break_policy default "cost" ("mass" and "headroom" selectable by callers/Stage 0 strata); Q2: widen batt_mass_frac bounds [0.16, 0.36] to [0.08, 0.48] (keep "baseline": 0.27); Q3: refer to adjusted deadlines (Technical Freeze Dec 13, Team Registration Dec 18 17:00 ET, State Submission Dec 23 17:00 ET) and record Tier-H2 low-Re accuracy refinement + post-Dec 500+ SKU expansion as stretch options without altering core Stage 0 scope.
- **Why / Continuity Link:** Continues from Row 9 Tier-H2 validation and forensic audit of the 50,000-row Stage 0 corpus: fixes dead payload_kg/headwind_mps physics, 4-way ESC snapping collision (159 vs 19,580), parent-child train/val/test leakage, 15S/16S/Allied scarcity, tri-state Tier-H1 label flips, and 35.9% batt_mass_frac clipping before locking Stage 0 and building Stage C.

### 2026-12-06 — Stage C DeepSets CFM Architecture & Pre-Run Feasibility Prediction *(Ref: `uncommitted`)*
- **Pre-Run Prediction (`α`):** I'm going to predict roughly 2 out of 5 will pass the entire tier L. Some of them could fail because Stage C generates completely invalid geometry that will violate physics.
- **Student Decision (`γ`):** Q1: Encode all numeric SKU datasheet specs dynamically discovered from ProblemSchema.catalog + cost/integrated-ESC/max-series/category one-hot in DeepSets; Q2: Build locked v3.2 4-block width-256 AdaLN ResMLP + Per-Category Mean+Max DeepSets baseline (~0.85M params, 150 epochs on RTX 3080, val-only CFG sweep) and defer 2-5M/ensemble scaling experiments to post-core stretch to protect Dec 8 Stage C target and Dec 13 Adjusted Freeze.
- **Why / Continuity Link:** Continues from Row 10 Stage 0 v2 corpus lock (50,000 rows, 19.90% total feasible, 5.59% Phase-1 Sobol, 0 leakage): Stage C trains directly on feasible and counterexample trajectories before Stage B ParEGO-TuRBO refinement.

### 2026-12-08 — Post-December Scope Lock: Materials, Propellers, Fuselage/Cooling & Variable Rotor Topology *(Ref: `uncommitted`)*
- **Student Decision (`γ`):** Keep the 26-D schema frozen through the Dec 13 Adjusted Technical Freeze and Dec 23 State Submission; bank four student-identified physical/supply-chain gaps for Post-December v3.2 expansion and document them honestly in the 10-page PDF Scope Boundaries & Scalability section.
- **Why / Continuity Link:** Student audited the 26-D Stage C vector and identified 4 real-world omissions: (1) structural material properties beyond isotropic CFRP (stiffness/aeroelastic flutter, brittleness/impact delamination, PAN precursor traceability), (2) fuselage aero/lift/CG/wake coupling and active thermal management (NACA duct + PWM hover fan vs. passive convection h=5-10 W/m2K, directly tied to the -20C cold-soak cliff), (3) discrete propeller SKUs (diameter/pitch/BEMT kV matching, critically reinforced by China's Nov 18 2026 MOFCOM Announcement No. 49 Item 9A901.c carbon propeller export controls), and (4) variable rotor count (4 vs 6 vs 8 lift motors). Materials, propellers, and thermal kits plug directly into v3.2 ProblemSchema + DeepSets + sub-oracles with zero AI-core rewrite; variable rotor topology is banked as a post-December multi-architecture / graph-CFM upgrade.

### 2026-12-08 — Stage B Pre-Flight Fixes & Arm 1 PRC Anchor Approval *(Ref: `uncommitted`)*
- **Student Decision (`γ`):** Approved Q1 (patch tier_h1_uav.py XFoil ASEQ/CL guards and sampler.py EoL _table_cache spec hash before Stage B) and Q2 (anchor Arm 1 on PRC-to-NDAA bans from documented PRC COTS baseline EVE 40PL + T-Motor MN6007II + Hobbywing 80HV + T-Motor MN5008; nominal baseline on interior-hole/EoL/Arctic shocks). Deferred Row 11 beta explain-back to revisit later.
- **Why / Continuity Link:** Continues from Row 11 Stage C verification and DeepInvestigator Stage B audit.
