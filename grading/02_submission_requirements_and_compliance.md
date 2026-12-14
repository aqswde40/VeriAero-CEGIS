# 02 — Official Submission Requirements, PDF Blueprint & Compliance Checklist

**Competition:** 2027 Presidential SI Challenge — High School **Trailblazer Track**  
**Official Portal:** `https://orise.orau.gov/si-challenge/requirements.html` & `rules.html`

---

## 1. Hard Deliverable Format Constraints

### A. Written Project Proposal (Single PDF)
| Rule | Exact Limit | Failure Consequence |
| :--- | :--- | :--- |
| **File Format** | Single `.pdf` file | Portal rejection / non-scoring |
| **Max File Size** | **`<= 30 MB`** | Upload blocked |
| **Page Count** | **`<= 10` body pages PLUS `1` Title Page (`11` pages max total)** | Excess pages ignored or penalized/disqualified |
| **Minimum Font Size** | **`>= 12-point`** body text *(keep figure/table labels legible as well)* | Compliance violation |
| **Required Content** | **All 9 Trailblazer sections** present & clearly labeled | Missing rubric evidence / compliance risk |

### B. Demonstration Video
| Rule | Exact Limit | Failure Consequence |
| :--- | :--- | :--- |
| **Max Duration** | **`<= 4:00` (`240 s`)** — target **`3:50`** (`230 s`); **credits must fit inside 4:00** | Judges stop watching at `4:00` |
| **Max File Size** | **`<= 300 MB`** (if uploaded/hosted) | Upload failure |
| **Access / Link** | Working link embedded on **PDF Title Page**, publicly accessible with **NO password** | `0 / 10` Video Quality |
| **Orientation / Authorship** | Horizontal if filmed on phone; external editing allowed, **all content/subjects student-generated** | Compliance risk |

---

## 2. Exact 9-Section Trailblazer PDF Blueprint (`1` Title Page + `10` Body Pages)

> **Guidebook Reference:** ORISE Guidebook pp. 17–23 defines formatting and section expectations (spot-check raw PDF on `orise.orau.gov/si-challenge/resources.html` before final Dec 21 freeze).

| # | Official Section | Page Budget | Mandatory Elements to Include | VeriAero-CEGIS Content Mapping |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **Title Page** | **1 pg** *(excluded from 10-pg body limit)* | • Project Title<br>• Student member name(s), school/homeschool, grade (`11th`)<br>• Team Leader name & school/community group (`i-Grad` CCSD teacher)<br>• **Working no-password public video URL** | `VeriAero-CEGIS v3.2: Multi-Fidelity Verified Generative Design for Supply-Shock Resilient UAVs` + Jonah + i-Grad Team Leader + tested incognito video URL |
| **2** | **Summary** | **`<= 1.0` pg** *(strict 1-pg max)* | • Core goal & why it matters<br>• Who is affected & how<br>• How SI helps & specific SI tools/platforms used<br>• Why it is a **novel/unique approach to a national challenge**<br>• Deepened understanding of **responsible SI use** | Concise executive brief: NDAA/PRC drone supply shock → hybrid DeepSets CFM + ParEGO-TuRBO + CEGIS + SU2 → key `n=12` ablation & `P_ops` headline numbers → NASA-STD-7009B non-airworthiness discipline |
| **3** | **The Objective** | **`0.75` pg** | • National challenge/opportunity & motivation<br>• Who is impacted & stands to benefit<br>• **Supporting research/evidence** proving urgency | NDAA Sec. 848 + MOFCOM export restrictions on 25 kg Group-2 VTOL components; why manual re-engineering fails under coupled battery/motor/wing/OEI physics |
| **4** | **The Solution** | **`2.5` pg** | • Complete SI architecture & practical workflow<br>• Why it is optimal<br>• **Alternative methods tried & why they failed (with evidence)**<br>• Specific SI tools/methods & why SI makes it superior | Domain-agnostic kernel (`ProblemSchema`/`DesignIR`/`DisciplineOracle`), Stage 0 v2 (`50k+600`), Stage C (`1.24M` DeepSets CFM + dampened CFG), Stage B (`ResidualGP` + 4-TR ParEGO-TuRBO + CTS), CEGIS Falsifier, Arm 1–4 comparisons + architecture diagram + Streamlit `app.py` overview |
| **5** | **Research Supporting the Novel Approach** | **`2.25` pg** | • Survey of existing tools/methods addressing similar challenges<br>• **Concrete validation & evidence proving originality and unaddressed gap** | **Primary `eval_quarantine/` section (35 pts at stake between Novelty 15 + Validation 20!):** Literature/method comparison table + locked `n=12` 5-arm ablation HV/feasibility plots + `100`-scenario $P_{\text{ops}}$ + Wilcoxon/Holm-Bonferroni stats + `24–36` SU2 finalist audit & `7/7` airfoil parity chart (`outputs/diagnostics/tier_h2_parity_comparison.png`) |
| **6** | **Safety** | **`1.0` pg** | • **Physical & emotional safety** safeguards<br>• **Data security & privacy** safeguards<br>• Responsible SI limitations & risk mitigation | `CredibilityEvidenceCard` (`GREEN/AMBER/RED`, `K_max_tilde`, Mach/Re bounds), `VerificationCoverageLedger` (5 physical test gates), explicit non-certification disclaimer, `-20°C` OEI + `FS=1.5` physical guards, 100% synthetic/public zero-PII data, non-kinetic/civil-resilience scope |
| **7** | **Learning Achievements** | **`1.25` pg** | • Team member roles & responsibilities<br>• Individual learning takeaways<br>• **Challenges overcome & how SI/AI outputs were verified**<br>• **Team Leader support/guidance** | Solo student architect/verifier + i-Grad teacher Team Leader oversight; **4 concrete bug catches** (`Oswald > 1.0`, `E387` SU2 `2.8x` drag, `159 vs 19,580` ESC collision, `Tier-L` vs `Tier-H1` crossover); summary of `docs/ai_disclosure_log.csv` & `docs/student_decisions.md` |
| **8** | **Next Steps** | **`0.75` pg** | • What changes with **3 extra weeks** (Regional sprint)<br>• Changes for Regional/National competitions<br>• Requirements to become a **fully deployable, scalable tool** | 3-week Regional sprint (post-State UX/user-testing, Marketing Plan, `SD7037` low-Re tuning); National Finals readiness (User Guide, Poster); **4 banked Post-Dec expansions** (materials/flutter, fuselage/active NACA cooling, propeller BEMT SKUs, variable 4/6/8-rotor graph CFM) + Tier H3 (`OpenVSP`/`CalculiX`/`JSBSim`) |
| **9** | **References and Acknowledgements** | **`0.5` pg** | • Citations for **ALL primary sources, datasets, libraries, and AI/SI tools** used in development AND submission prep<br>• Acknowledgements (Team Leader, school) | Peer-reviewed/official refs (CFM, DeepSets, TuRBO, NASA-STD-7009B, UIUC/NASA TMR wind tunnel, NDAA/MOFCOM), open-source stack (`PyTorch`, `BoTorch`, `OpenAeroStruct`, `XFoil 6.99`, `SU2 8.6.0`, `NeuralFoil`, `Streamlit`), **explicit AI coding assistant disclosure + `docs/ai_disclosure_log.csv` summary** |

*(Total body allocation: `1.0 + 0.75 + 2.5 + 2.25 + 1.0 + 1.25 + 0.75 + 0.5 = 10.0` pages + `1` Title Page = `11` pages max.)*

---

## 3. Suggested `3:50` Video Script Architecture (`<= 4:00` Hard Cap)

| Timestamp | Segment | Visual / Action | Rubric Target |
| :---: | :--- | :--- | :--- |
| `0:00 – 0:30` | **National Hook** | Student on camera (horizontal 1080p): why NDAA/PRC component bans freeze U.S. UAV fleets & why manual swaps break coupled physics | `Objective` + `National Reach` |
| `0:30 – 1:20` | **Novel Architecture** | Clean animated diagram: `Stage C` DeepSets CFM (catalog-hole slope field) → `Stage B` ParEGO-TuRBO → `Adversarial Falsifier` → `SU2` | `SI Solution` (20) + `Novelty` (15) |
| `1:20 – 2:15` | **Live Software Demo** | **Live `app.py` Streamlit NDAA Swap Cockpit**: ban a PRC battery/ESC live → sub-second Stage C synthesis → Pareto frontier + Tier-H1 check + `CredibilityEvidenceCard` | `Video Quality` (10) + `SI Solution` (20) |
| `2:15 – 3:05` | **Validation & Evidence** | `n=12` 5-arm ablation chart + `SU2` parity plot + honest `UNRESOLVED_NUMERICAL` & `K_max_tilde` safety boundary callout | `Use & Validation` (20) + `Safety` (10) |
| `3:05 – 3:50` | **Learning, Safety & Future** | Student reflection on catching real physics bugs (`Oswald > 1.0`, `ESC` collision), non-certification disclaimer, post-Dec roadmap + **credits inside 3:50** | `Process & Learning` (15) + `Safety` (10) |

---

## 4. Eligibility, Consent & Zero-Tolerance Disqualification Checklist

**Every item below is a hard pass/fail compliance gate:**

- [ ] **U.S. Residency & Enrollment:** Student is a U.S. citizen, U.S. national, or lawful permanent resident enrolled in an eligible U.S. Grades 9–12 school (Georgia CCSD / i-Grad).
- [ ] **Solo Team Leader Rule:** Because Jonah is a 1-student team, the adult Team Leader (`>= 21`) **MUST be a teacher from Jonah's own school (i-Grad)**.
- [ ] **Registration Cutoff:** Team registered in the ORISE portal **before `Dec 18, 2026, 5:00 PM ET`** *(note: CCSD Winter Break begins Dec 21)*.
- [ ] **Signed Consent Forms Uploaded:**
  - [ ] Signed **Parental and Legal Guardian Consent and Media Release (Student Participants)**
  - [ ] Signed **Adult Consent and Media Release (Team Leader)**
- [ ] **100% Post-Aug 1, 2026 Originality:** All code, experiments, figures, narrative, and video created specifically for the 2027 Challenge after August 1, 2026.
- [ ] **Complete AI & Tool Disclosure (Zero Placeholders):**
  - [ ] `python scripts/log_ai_disclosure.py status --strict` exits `0` (zero `NO_STUDENT_RESPONSE_YET`, `PENDING_`, or `<STUDENT:` tokens).
  - [ ] All AI coding tools, LLMs, solvers, and datasets explicitly cited in Section 9 (`References and Acknowledgements`) and Certification of Originality.
- [ ] **PDF Technical Check:** Single `.pdf`, `<= 30 MB`, `<= 11` pages total (`1` Title + `<= 10` body), `>= 12-pt` font, all 9 sections present.
- [ ] **Video Incognito Check:** Link on Title Page opens in a logged-out incognito browser with **no password**, plays cleanly, and total runtime (including credits) is `<= 4:00`.
- [ ] **Submission Cutoff:** Team Leader uploads final PDF + confirms portal receipt **by `Dec 22, 2026`** (24-hour buffer ahead of **`Dec 23, 2026, 5:00 PM ET`**).
