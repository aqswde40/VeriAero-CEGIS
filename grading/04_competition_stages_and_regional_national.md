# 04 — Competition Progression: State → Regional → National Finals

**Competition:** 2027 Presidential SI Challenge — High School **Trailblazer Track**  
**Geographic Region:** **Southeast** *(5 geographic regions across U.S. states, D.C., and territories)*

---

## 1. End-to-End 2027 Progression Timeline

| Stage | Dates | Format & Deliverables | Judging Focus |
| :--- | :--- | :--- | :--- |
| **1. Registration** | By **Dec 18, 2026 (`5:00 PM ET`)** | Portal registration by i-Grad Teacher Team Leader + Youth & Adult Consent forms | Eligibility verification *(CCSD Winter Break starts Dec 21)* |
| **2. State Level** | Submit by **Dec 23, 2026 (`5:00 PM ET`)**<br>Results by **Feb 15, 2027** | Single PDF (`<= 10` body + Title Page, `<= 30 MB`, `>= 12-pt`) + public no-password Video (`<= 4:00`) | 100-pt Trailblazer Rubric + Pre-Scoring Gatekeepers (`Originality` + `National Reach`) |
| **3. Regional Level** | **Mar 4 – Apr 8, 2027**<br>Winners by **Apr 20, 2027** | **Live virtual presentation + Judge Q&A** + 3-week post-State progress update | Live defense of SI concepts, validation rigor, technical progress since State, & audience/market readiness |
| **4. National Finals** | **Jun 6 – Jun 9, 2027**<br>*(Washington, D.C.)* | **Fully developed & tested SI tool** + **Presentation Poster** + **User Guide** + **Marketing Plan** | End-to-end working technology, Trailblazer commercialization/deployment plan, live showcase |

---

## 2. Regional Virtual Q&A Preparation (Expect Hard Technical Probes)

Because Regional judges come from **industry, academia, and federal agencies**, expect pointed questions aimed specifically at exposing black-box AI use or unverified engineering claims:

1. **"How do we know Stage C isn't just memorizing training designs or violating physics?"**
   - *Answer Anchor:* Lineage-grouped `80/10/10` splits (`0` parent-child overlap), **Catalog-Hole Dropout** (`20–60%` masked SKUs forcing unseen BOM generalization), `eval_quarantine/` held-out scenarios, tri-state `UNRESOLVED_NUMERICAL` accounting, and independent `OpenAeroStruct` / `XFoil` / `SU2` verification.
2. **"Why didn't standard Bayesian Optimization (`Arm 3a`) or nearest-neighbor retrieval (`Arm 3b`) work just as well?"**
   - *Answer Anchor:* Cite exact `n = 12` quarantined HV, feasibility, and Holm-Bonferroni `p`-values; explain how cold TuRBO wastes high-fidelity budget navigating incompatible discrete motor/ESC/battery combinations, while retrieval breaks under compound OOD shifts (e.g., NDAA ban + Arctic `-20°C` + headwind).
3. **"Your `SU2` validation showed `+25.8%` drag error on `SD7037`—doesn't that invalidate your physics?"**
   - *Answer Anchor:* Strongest process answer! Explain that Jonah personally caught the `SD7037` laminar-separation-bubble residual, why `Tier-H1` (`XFoil`) handles attached cruise well while `Tier-H2` (`SU2`) provides independent high-AoA/stall cross-checking, and how `CredibilityEvidenceCard` explicitly surfaces model uncertainty instead of hiding it.
4. **"Did an AI coding assistant build this for you, or did you actually engineer it?"**
   - *Answer Anchor:* Show `docs/ai_disclosure_log.csv` + `docs/student_decisions.md` + specific bugs Jonah caught (`Oswald > 1.0`, `E387` `2.8x` drag, `159 vs 19,580` ESC tie-break collision) and explain CFM / quadratic voltage collapse / OEI equilibrium directly using AP Calc BC & AP Physics C.
5. **"Would you fly a real 25 kg drone straight out of VeriAero-CEGIS?"**
   - *Answer Anchor:* **No.** Point directly to `VerificationCoverageLedger` (`Tier H3a/b/c` open virtual gaps + 5 mandatory physical test gates) and NASA-STD-7009B non-certification placard.

---

## 3. Foreshadowing Regional & National Deliverables in Dec 23 Section 8 (`Next Steps`)

The ORISE rules specifically ask Section 8 (`Next Steps`) to address **what changes in the 3-week Regional sprint** and **what is needed for a fully deployable tool** (matching the National Trailblazer **User Guide**, **Marketing Plan**, and **Poster**):

1. **3-Week Post-State Regional Sprint (Feb–Mar 2027):**
   - Conduct structured target-audience validation with U.S. UAV builders / collegiate SAE Aero or university aerospace advisors.
   - Draft the Trailblazer **Marketing & Adoption Plan** (value proposition for domestic Group-2 UAV integrators facing NDAA compliance deadlines).
   - Refine `Tier-H2` low-Re transition tuning (addressing the banked `SD7037` `+25.8%` drag stretch item) and harden `app.py` UX from user feedback.
2. **National Finals & Post-December Architectural Roadmap (Banked in `docs/student_decisions.md`):**
   - **Domain-Agnostic Catalog Expansion (`500–5,000+` SKUs):** Plug directly into existing `CategoryDeepSetsEncoder` + 3-stage tie-break cascade with zero AI-core rewrite.
   - **4 Student-Audited Physics Extensions:** (1) anisotropic composite layup & aeroelastic flutter, (2) fuselage aero/CG/wake + active NACA-duct battery cooling, (3) discrete propeller SKUs (`BEMT` kV-matching under export controls), and (4) variable 4/6/8-rotor topology via graph-CFM.
   - **Tier H3 Digital Twin Gates:** `OpenVSP`/`VSPAERO` (3D rotor wake), `CalculiX` (3D composite joint FEA), and `JSBSim` (6-DoF SITL), plus Trailblazer **User Guide** & **National Showcase Poster**.
