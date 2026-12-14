# 01 — Official Trailblazer Track Rubric & VeriAero-CEGIS Evidence Map

**Competition:** 2027 Presidential SI Challenge — High School **Trailblazer Track** (Grades 9–12)  
**Total Score:** `100` Points (after passing mandatory Pre-Scoring Eligibility Gatekeepers)

---

## 1. Pre-Scoring Eligibility Gatekeepers (Pass/Fail Before Judging)

Judges screen every Trailblazer submission against two mandatory track gates before assigning points. **Failing either gate causes automatic downgrade to the Standard Track or disqualification.**

### Gatekeeper A: Originality and Creativity
- **Official Requirement:** Propose a genuinely new, unique, thoughtful SI technology/method rather than repackaging an off-the-shelf tool or building a thin LLM/chatbot wrapper.
- **How VeriAero-CEGIS Clears It:**
  - Builds a custom **domain-agnostic hybrid generative + active-verification kernel**: `CategoryDeepSetsEncoder` with Catalog-Hole Dropout + Conditional Flow Matching (`Stage C`, 1,243,354 params in `src/veriaero/stage_c/`) paired with Dirac-0 gated `ResidualGPEnsemble` + 4-Trust-Region Constrained ParEGO-TuRBO (`Stage B` in `src/veriaero/stage_b/`) and an `AdversarialCornerFalsifier` closing a **CEGIS** (Counterexample-Guided Inductive Synthesis) loop.
  - Zero LLM wrapper dependency at design-synthesis runtime: solves a 26-D mixed-discrete/continuous aerospace design space against real multi-fidelity physics (`NeuralFoil`, `cvxpy` QP, `OpenAeroStruct` FEM, patched `XFoil 6.99`, `SU2 8.6.0` RANS).

### Gatekeeper B: National Reach
- **Official Requirement:** Address a challenge/opportunity that impacts the United States broadly—not merely a single school, city, or local community.
- **How VeriAero-CEGIS Clears It:**
  - Directly targets a documented **U.S. national supply-chain and aerospace resilience crisis**: **NDAA Section 848** restrictions and PRC component bans / export controls (e.g., China MOFCOM export controls) on small/medium UAV ecosystems (`25 kg` Group-2 VTOL platforms).
  - Demonstrates instant, physics-verified **catalog-hole adaptation**: when approved battery, motor, or ESC SKUs disappear overnight or operate in extreme Arctic/hot-gust envelopes, VeriAero-CEGIS resynthesizes compliant, flyable domestic/allied designs in seconds rather than requiring months of manual aerospace redesign.

### Gatekeeper C: Administrative & Originality Compliance
- **Official Requirement:** U.S. citizen/national/LPR K–12 student; Team size 1–5; adult Team Leader `>= 21` (**for a solo 1-person team, MUST be a teacher from the student's own school**); Youth + Adult Consent & Media Release forms; `100%` original content created after **August 1, 2026**; full AI/tool and source disclosure.

---

## 2. Trailblazer Track vs. Standard Track Weighting Shift

Understanding **why** Trailblazer differs from Standard prevents misplaced engineering effort:

| Criterion | Trailblazer Track (High School) | Standard Track (Reference) | Strategic Implication for VeriAero-CEGIS |
| :--- | :---: | :---: | :--- |
| **SI Solution** | **20 pts** *(2nd Tie-Break)* | 20 pts *(2nd Tie-Break)* | Must explain exact architecture, alternatives tried/failed, and live operation. |
| **Use and Validation of SI Concepts** | **20 pts** *(+10 pts!)* | 10 pts | **Double weight!** Judges heavily grade statistical proof, ablations, error bars, out-of-distribution tests, and honest failure accounting. |
| **Research Supporting Novelty** | **15 pts** *(1st Tie-Break)* | *(15 Research & Accuracy)* | **1st Tie-Break!** Requires concrete literature/baseline evidence proving why existing methods fail where VeriAero-CEGIS succeeds. |
| **Process and Learning** | **15 pts** | 15 pts | Must show authentic student iteration, bug catches, ownership decisions, and verified AI output checks. |
| **Objective Definition and Relevance** | **10 pts** | 10 pts | Clear national problem framing with cited supply-chain & engineering evidence. |
| **Safety** | **10 pts** | 10 pts | Physical/emotional safety, data security, AND explicit AI/simulation scope boundaries (never overclaim airworthiness). |
| **Video Quality** | **10 pts** | 10 pts | Crisp `<= 4:00` public video proving live functionality (`app.py`), not just slides. |
| **Originality and Creativity** | *Eligibility Check* | 10 pts *(1st Tie-Break)* | Moved to mandatory pre-scoring gate in Trailblazer. |
| **Total** | **100 pts** | **100 pts** | |

---

## 3. Criterion-by-Criterion Deep Breakdown

### Criterion 1: SI Solution — `20 Points` *(2nd Tie-Break)*
- **Official Judge Expectation:** Thorough explanation of how the novel SI technology applies to the national challenge, detailing system architecture, SI methods/tools/platforms, **alternative methods tried and why they failed (with evidence)**, and practical end-to-end execution.
- **Exact VeriAero-CEGIS Evidence:**
  - Modular domain-agnostic contracts: `src/veriaero/contracts/schema.py` (`ProblemSchema`, `DesignIR`, `CompatibilityGraph`), `src/veriaero/contracts/types.py`.
  - Stage 0 Corpus & Rebalancing: `src/veriaero/data_factory.py` (`50,000` Tier-L + `600` Tier-H1 rows, lineage-grouped 80/10/10 splits).
  - Stage C DeepSets CFM + Limited-Interval Dampened CFG: `src/veriaero/stage_c/` (`catalog_encoder.py`, `model.py`, `dataset.py`, `trainer.py`, `sampler.py`).
  - Stage B Multi-TR ParEGO-TuRBO + Residual GPs + CEGIS Falsifier: `src/veriaero/stage_b/` (`residual_gp.py`, `turbo.py`, `falsifier.py`).
  - Honest Baselines (`Alternatives Tried`): `src/veriaero/baselines/` (`arm1_fixed_bom.py`, `arm2_stage_c_only.py`, `arm3a_cold_turbo.py`, `arm3b_corpus_retrieval.py`).
  - Interactive Cockpit: `app.py` *(to be built)* showing live NDAA/catalog-hole swap.
- **What Wins Top-Band Points (`19–20/20`):**
  - Clear end-to-end visual architecture diagram (`Stage 0 → Stage C → Stage B → Falsifier/CEGIS → Tier-H2 SU2 Audit`) written at an intuitive level without hiding the math.
  - Quantitative proof from the **5-arm ablation** explaining *why* simpler alternatives fail: Arm 1 (fixed BOM) fails hard under PRC bans; Arm 2 (generative-only) misses coupled Tier-H1 aeroelastic/XFoil margins; Arm 3a (cold TuRBO) wastes evaluations finding valid discrete combos; Arm 3b (corpus retrieval) struggles on unseen catalog holes vs. Arm 4 (full VeriAero-CEGIS).
  - Real **CEGIS** improvement demonstrated (counterexamples harvested from falsifier actually improve post-CEGIS robustness, not just a flat smoke run).
- **Point-Loss Traps & Anti-Patterns:**
  - Describing Stage C/B as generic "AI magic" without explaining how DeepSets handles variable/dropped catalogs or how TuRBO bridges Tier-L to Tier-H1.
  - Leaving CEGIS retraining at the `8`-epoch smoke check where Arctic pass rate stayed `12% → 10%` (`data/stage_b/dev_gate_metrics.json`).
  - Hard-coding UAV equations inside `stage_c/` or `stage_b/` (breaks the domain-agnostic architecture claim; already guarded by `tests/test_engineering_audit.py`).

---

### Criterion 2: Use and Validation of SI Concepts — `20 Points` *(Trailblazer Elevated)*
- **Official Judge Expectation:** Sound, well-reasoned, clearly justified, realistic use of SI methods paired with **rigorous validation**: accuracy/error metrics, stress-testing under edge cases, strict train/validation/test isolation, and honest reporting of failure rates.
- **Exact VeriAero-CEGIS Evidence:**
  - Multi-Fidelity Physics Stack: `src/veriaero/physics/tier_l_uav.py`, `src/veriaero/physics/tier_h1_uav.py`, `src/veriaero/physics/airfoil_cst.py`.
  - Native Solvers & Parity Benchmarks: `src/veriaero/solvers/xfoil_runner.py`, `src/veriaero/solvers/su2_runner.py`, `data/validation/su2_day3_parity.json`, `data/validation/su2_naca_ext.json`, `outputs/diagnostics/tier_h2_parity_comparison.png`.
  - Tri-State Solver Accounting: `SolverStatus` (`RESOLVED_PASS`, `RESOLVED_VIOLATION`, `UNRESOLVED_NUMERICAL`) + `BudgetLedger` + `HostProvenance` (`C2-WSL2`).
  - Quarantine & Audit Tests: `tests/test_quarantine_firewall.py`, `tests/test_engineering_audit.py`, `tests/test_stage0_factory.py`, `tests/test_stage_c.py`, `tests/test_stage_b.py` (`52/52` passing at Dev Gate).
  - Confirmatory Suite *(Next Milestone)*: `eval_quarantine/` locked `n = 12` 5-arm ablation + `100`-scenario $P_{\text{ops}}$ + Binomial Sign / Wilcoxon + Holm-Bonferroni stats + `24–36` overnight `SU2 8.6.0` finalist audits.
- **What Wins Top-Band Points (`19–20/20`):**
  - Clean separation between **Dev** (`stage0` train/val + 4 Dev-OOD scenarios) and **Quarantined Held-Out Evaluation** (`eval_quarantine/`, zero imports from `src/`).
  - Matched Tier-H1 evaluation budgets across all 5 arms tracked by `BudgetLedger`, with **every** `UNRESOLVED_NUMERICAL` call debited and reported transparently alongside `RESOLVED_PASS` and `RESOLVED_VIOLATION`.
  - Nonparametric paired statistical tests (Wilcoxon signed-rank / Binomial Sign with Holm-Bonferroni family-wise correction) on `n = 12` held-out scenarios, all logged with accurate `git_commit` SHA on `C2-WSL2`.
  - External wind-tunnel parity (`7/7` airfoil physical bands passed, honestly disclosing `SD7037` `+25.8%` drag gap and why `SU2` serves as an independent finalist audit gate).
- **Point-Loss Traps & Anti-Patterns:**
  - Running confirmatory ablations with an uncommitted repo so `HostProvenance.git_commit` stamps a stale SHA (like `7ef9841` in `dev_gate_metrics.json`).
  - Counting `UNRESOLVED_NUMERICAL` solver crashes as "physical violations" or silently filtering them out of success denominators.
  - Evaluating Arm 1–3b with nerfed/strawman budgets or uncalibrated hyperparameters.
  - Peeking at `eval_quarantine/` test scenarios to tune Stage C/B hyperparameters.

---

### Criterion 3: Research Supporting Novelty — `15 Points` *(1st Tie-Break!)*
- **Official Judge Expectation:** Thorough, well-cited background research into existing tools/approaches addressing similar problems, proving with concrete evidence that VeriAero-CEGIS fills a genuine unaddressed gap. **This is the 1st Tie-Break criterion.**
- **Exact VeriAero-CEGIS Evidence:**
  - Literature/tool contrast to cite & verify:
    1. **Traditional MDO / Surrogate BO (e.g., `OpenAeroStruct`, single-TR TuRBO / `Arm 3a`):** Requires full re-optimization from cold start per supply shock and struggles with mixed discrete-SKU compatibility constraints.
    2. **Standard Deep Generative Design / Vanilla CFM (`Arm 2`):** Assumes a fixed feature schema or fixed parts catalog; fails when SKUs vanish (`catalog holes`) and lacks downstream high-fidelity verification (`XFoil`/FEM).
    3. **Corpus / Database Nearest-Neighbor Retrieval (`Arm 3b`):** Cannot extrapolate cleanly when multiple simultaneous constraints shift (e.g., NDAA ban + Arctic cold-soak + headwind + battery EoL).
    4. **Single-Fidelity Low-Order Sizing Tools:** Miss coupled aeroelastic/low-Re transition failures (`Tier-L` vs `Tier-H1` discrepancy sweep in `outputs/diagnostics/tier_l_vs_h1_*.png`).
  - **Catalog & Regulatory Grounding:** `data/catalog/uav25kg_catalog.json` (`44` origin-audited SKUs with `ALLIED`/`PRC`/`US_DESIGNED_PRC_MFG` tags and documented pricing) + NDAA Section 848 + Nov 2026 MOFCOM export control research in `docs/student_decisions.md`.
- **What Wins Top-Band Points (`14–15/15`):**
  - A crisp **Comparison Matrix** in the PDF contrasting `Traditional MDO`, `Cold TuRBO (Arm 3a)`, `Retrieval + TuRBO (Arm 3b)`, `Generative-Only (Arm 2)`, and `VeriAero-CEGIS (Arm 4)` across: *handles vanished SKUs*, *zero-shot speed*, *high-fidelity physical verification*, and *worst-case corner robustness*.
  - Quantified novelty gap directly supported by `eval_quarantine/` metrics and cited aerospace/ML literature (CFM, DeepSets, TuRBO, NASA-STD-7009B).
- **Point-Loss Traps & Anti-Patterns:**
  - Claiming "nobody has ever done UAV optimization or generative design before" (false—judges know MDO and diffusion/CFM exist; the novelty is **combining permutation-invariant catalog-hole CFM + residual multi-TR BO + adversarial CEGIS + tri-state NASA-STD-7009B credibility placarding** for supply-shock aerospace design).
  - Uncited claims about competitor tools or regulations.

---

### Criterion 4: Process and Learning — `15 Points`
- **Official Judge Expectation:** Clear documentation of the development lifecycle, planning steps, individual team member roles (or solo student + teacher Team Leader support), iterative debugging, obstacles overcome, **independent verification of AI/SI outputs**, and authentic learning.
- **Exact VeriAero-CEGIS Evidence:**
  - `docs/ai_disclosure_log.csv` (7-column machine-verified audit trail; checked by `scripts/log_ai_disclosure.py status --strict`).
  - `docs/student_decisions.md` (authentic pre-run predictions `α`, adversarial edge-case probes `α`, 2-sentence AP-level explain-backs `β`, and strategic decisions `γ`).
  - `AGENTS.md` (student-proactive 4-Part Flight Test Card contract).
  - Real documented student catches (huge rubric asset!):
    - Row 4: Challenged assumption that Tier-L always over-predicts Tier-H1 stress/CDi → drove twist × taper crossover sweep.
    - Row 5: Caught Tier-H1 effective Oswald efficiency `> 1.0` → drove `num_y=29` spanwise mesh refinement.
    - Row 6: Caught `E387` `UNRESOLVED_NUMERICAL` (`2.8x` drag error) → drove multigrid + momentum-aware SU2 convergence fix.
    - Row 9: Caught `SD7037` `+25.8%` drag gap AND `159` vs `19,580` ESC snapping collision → drove 3-stage tie-break cascade & Stage 0 corpus rebalance.
    - Row 11: Questioned whether `86–90%` Stage C pass rates reflected real physics or calibrated hallucination; audited 26-D vector to bank 4 post-Dec gaps (`materials`, `fuselage/cooling`, `propellers`, `rotor topology`).
- **What Wins Top-Band Points (`14–15/15`):**
  - Zero `NO_STUDENT_RESPONSE_YET` placeholders (`python scripts/log_ai_disclosure.py status --strict` exits `0`).
  - Highlight **3–4 specific student-caught bugs/pivots** in the PDF's `Learning Achievements` section, showing how AP Calculus BC, AP Physics C (Mech & E&M), and AP CS A were actively used to audit AI-assisted code.
  - Explicit description of Team Leader (i-Grad CCSD teacher) oversight and guidance.
- **Point-Loss Traps & Anti-Patterns:**
  - AI fabricating student verification text or leaving `NO_STUDENT_RESPONSE_YET` in `docs/ai_disclosure_log.csv`.
  - Omitting AI coding partner disclosure in `References and Acknowledgements` (risks disqualification!).
  - Listing only generic "we learned Python and teamwork" instead of concrete technical hurdles overcome.

---

### Criterion 5: Objective Definition and Relevance — `10 Points`
- **Official Judge Expectation:** Clear definition of a compelling national challenge, why it matters economically/strategically, who benefits, and evidence backing the need.
- **Exact VeriAero-CEGIS Evidence:**
  - Problem statement: U.S. domestic small/medium UAV manufacturers, emergency responders, infrastructure inspectors, and defense suppliers face acute supply-chain fragility when foreign components are banned (NDAA Sec. 848) or export-restricted, causing costly manual redesign cycles or unsafe ad-hoc part swaps.
  - Quantitative framing: `25 kg` Group-2 VTOL UAV mission coupling aerodynamics, composite wing structures, cold-soak battery electro-thermal collapse (`-20 °C` OEI), and 6-rotor single-motor-out trim—where swapping a single battery or ESC breaks mass, voltage, current, and CG equilibrium simultaneously.
- **What Wins Top-Band Points (`9–10/10`):**
  - Concise, cited national stakes upfront in `Summary` and `The Objective`, connecting federal supply-chain resilience directly to the coupled engineering bottleneck solved by VeriAero-CEGIS.
- **Point-Loss Traps & Anti-Patterns:**
  - Framing the project around offensive/kinetic military weapons (creates safety/ethics red flags); keep framing strictly on **supply-chain resilience, domestic component substitution, civil/public-safety/defense logistics, and flight-safety verification**.

---

### Criterion 6: Safety — `10 Points`
- **Official Judge Expectation:** Concrete safeguards for **(a) physical and emotional safety of users**, **(b) data security and privacy**, and **(c) responsible SI governance** (recognizing limitations, preventing misuse/hallucination).
- **Exact VeriAero-CEGIS Evidence:**
  - `src/veriaero/contracts/credibility.py`:
    - `CredibilityEvidenceCard` (`GREEN` / `AMBER` / `RED` placards) checking `UNRESOLVED_NUMERICAL`, out-of-envelope Mach (`> 0.30`) / Reynolds (`< 150,000`), and archive extrapolation (`K_max_tilde < 0.25`).
    - Explicit `DISCLAIMER_TEXT`: *"NASA-STD-7009B (March 5, 2024) & NASA-HDBK-7009B (Feb 3, 2026) aligned project self-assessment ONLY. Does NOT constitute NASA certification, FAA airworthiness approval, or a one-shot physical build guarantee."*
    - `VerificationCoverageLedger`: lists open virtual gaps (`Tier H3a/b/c`) and **5 mandatory physical test gates** (composite layup coupons, cyclic joint fatigue, high-current EMI/battery runaway, ground vibration testing/propeller balance, full-scale acoustic bench tests) before any real flight.
  - Data Privacy & Security: 100% synthetic/public aerodynamic and COTS catalog datasheet inputs (`data/catalog/uav25kg_catalog.json`)—zero PII, zero proprietary/classified military data, zero external telemetry/cloud storage of user designs.
  - Physical Safety Modeling: Cold-soak `-20 °C` OEI quadratic voltage-collapse guard, `FS = 1.5` composite wingbox safety factor, 6-rotor OEI trim equilibrium, and conservative `K_max_tilde` anti-hallucination warning.
- **What Wins Top-Band Points (`9–10/10`):**
  - Explicitly covering **all three pillars** required by the rubric: (1) physical airframe/user safety + NASA-STD-7009B non-airworthiness guardrails, (2) zero-PII local/sanitized data security + open-source public specs only, and (3) AI hallucination/extrapolation controls (`AMBER`/`RED` placards + tri-state solver honesty).
- **Point-Loss Traps & Anti-Patterns:**
  - Forgetting **data security / privacy** or **emotional/user safety** (judges look specifically for those words in `Safety`).
  - Claiming that passing SU2 means a drone is "flight-certified" or "ready to fly out of the box."

---

### Criterion 7: Video Quality — `10 Points`
- **Official Judge Expectation:** Clear, engaging, publicly accessible (`<= 4:00`, no password) video proving feasibility, live system capability, and national potential—with student-generated content.
- **Exact VeriAero-CEGIS Evidence:**
  - Live demonstration of `app.py` (Streamlit NDAA Swap Cockpit) running on `C2-WSL2` showing a live catalog-shock swap, Pareto frontier, `CredibilityEvidenceCard` placard, and verification audit trail, paired with `outputs/diagnostics/*.png` visualizations and student narration.
- **What Wins Top-Band Points (`9–10/10`):**
  - Hook in first 15 seconds on national supply-chain stakes → intuitive 45 s visual explanation of Stage C + Stage B + Tier-H1/H2 → **~45–60 s real-time screen capture of `app.py`** handling an NDAA ban + Arctic shock → clear ablation results & safety/credibility disclaimer → future roadmap. Target **`3:50`** (`<= 4:00` hard cap, credits included).
- **Point-Loss Traps & Anti-Patterns:**
  - Video > `4:00` (judges stop watching at `4:00`!), password-protected link, broken link, tiny unreadable UI text in screen recordings, or no live software demo.
