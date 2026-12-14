# VeriAero-CEGIS v3.2 — Presidential SI Challenge Grading & Evaluation Suite

**Competition:** 2027 Presidential SI (Super Intelligence) Challenge *(formerly Presidential AI Challenge)*  
**Track:** High School **Trailblazer Track** (Grades 9–12)  
**Host / Portal:** ORISE / ORAU (`https://orise.orau.gov/si-challenge/`) · Help Desk: `AI.Challenge@science.doe.gov`  
**Hard Cutoffs:** Team Registration **Dec 18, 2026 (`5:00 PM ET`)** · State Submission **Dec 23, 2026 (`5:00 PM ET`)**

> **Golden Rule for Coding Agents:** **`55 / 100` rubric points PLUS both tie-breakers** (`Research Supporting Novelty` = 1st tie-break, `SI Solution` = 2nd tie-break) are directly won or lost inside `eval_quarantine/`, `src/veriaero/`, and `src/veriaero/reporting/`. When including `Safety` (`10` pts) and `Process and Learning` (`15` pts), **`80 / 100` points** depend directly on engineering rigor, transparent verification, and honest disclosure in the codebase and docs.

---

## 📁 Suite Index & When Agents Must Read Each File

| File | Purpose | Read When... |
| :--- | :--- | :--- |
| [01_trailblazer_rubric.md](01_trailblazer_rubric.md) | Pre-scoring Eligibility Gatekeepers, full 100-pt Trailblazer rubric vs. Standard Track diff, repo evidence map, top-band criteria, and point-loss traps | Planning or evaluating any technical milestone, ablation, cockpit feature, or PDF narrative section |
| [02_submission_requirements_and_compliance.md](02_submission_requirements_and_compliance.md) | Hard PDF formatting rules, exact 9-section Trailblazer PDF blueprint + page budgets, 4-min video spec, consent/eligibility rules, and zero-tolerance disqualification checklist | Designing `app.py` for video capture, drafting the 10-page PDF, or running pre-submission audits |
| [03_agent_engineering_directives.md](03_agent_engineering_directives.md) | Actionable build-time directives across repo hygiene, CEGIS retraining, `eval_quarantine/` 5-arm ablation + SU2 finalist audit, `CredibilityEvidenceCard`, `src/veriaero/reporting/`, `app.py`, and student-in-the-loop logging | Implementing any code in `eval_quarantine/`, `src/veriaero/reporting/`, `app.py`, or running C2-WSL2 experiments |
| [04_competition_stages_and_regional_national.md](04_competition_stages_and_regional_national.md) | State → Regional (Southeast virtual Q&A + 3-wk sprint) → National Finals (Washington, D.C. Poster, User Guide, Marketing Plan) roadmap & likely judge questions | Drafting Section 8 (`Next Steps`) of the PDF or preparing student Q&A / post-December architecture |
| [rubric_schema.json](rubric_schema.json) | Machine-readable JSON encoding deadlines, gatekeepers, all 7 weighted criteria, tie-breakers, PDF/video specs, and repo evidence paths | Writing automated audit scripts, reporting summaries, or checklist validators |
| [sources_and_provenance.md](sources_and_provenance.md) | Verified official ORISE/ORAU & White House sources, retrieved dates, and explicit manual spot-check to-do for raw downloadable Guidebook/Scoring Guide PDFs | Auditing rubric provenance or completing the Dec 21 cold-read check |

---

## 🎯 Quick-Reference: Trailblazer 100-Point Rubric & Gatekeepers

### Pre-Scoring Gatekeepers (Must Pass Before Scoring)
1. **Originality and Creativity:** Genuinely new/unique SI technology (not a generic LLM/chatbot wrapper). *Failing downgrades entry to Standard Track or disqualifies.*
2. **National Reach:** Addresses a broad U.S. national challenge (resilient domestic 25 kg Group-2 VTOL UAV supply chains under NDAA Section 848 / PRC component bans & export controls), not merely a local/school issue.
3. **Administrative Compliance:** U.S. citizen/national/LPR K–12 student; solo entry requires adult Team Leader `>= 21` **who is a teacher at the student's own school**; Youth + Adult consent forms; 100% original work created post-**August 1, 2026**; complete AI/tool disclosure.

### 100-Point Scoring Matrix (`100` pts Total)

| Rank / Tie-Break | Criterion | Trailblazer Pts | Standard Track Pts | Primary VeriAero-CEGIS Code & Artifact Anchors |
| :--- | :--- | :---: | :---: | :--- |
| **2nd Tie-Break** | **SI Solution** | **20** | 20 | `src/veriaero/stage_c/`, `src/veriaero/stage_b/`, `src/veriaero/contracts/`, `app.py` |
| **Trailblazer Elevated** | **Use and Validation of SI Concepts** | **20** | 10 | `eval_quarantine/`, `src/veriaero/physics/`, `src/veriaero/solvers/`, `tests/`, `data/stage_b/dev_gate_metrics.json` |
| **1st Tie-Break** | **Research Supporting Novelty** | **15** | *(15 Research & Accuracy)* | `src/veriaero/baselines/` (Arms 1–3b), `src/veriaero/stage_c/catalog_encoder.py`, `src/veriaero/stage_b/residual_gp.py` |
| — | **Process and Learning** | **15** | 15 | `docs/ai_disclosure_log.csv`, `docs/student_decisions.md`, `scripts/log_ai_disclosure.py`, git commit history |
| — | **Objective Definition and Relevance** | **10** | 10 | `configs/uav25kg_schema.json`, `data/catalog/uav25kg_catalog.json` (NDAA / PRC origin tags & supply-shock scenarios) |
| — | **Safety** | **10** | 10 | `src/veriaero/contracts/credibility.py` (`CredibilityEvidenceCard`, `VerificationCoverageLedger`), tri-state `SolverStatus` |
| — | **Video Quality** | **10** | 10 | `<= 4:00` (`3:50` target) 1080p public no-password video featuring ~45 s live `app.py` cockpit demo |
| **Total** | | **100** | *(100)* | *(Trailblazer shifts Originality to Eligibility Gatekeeper and moves +10 pts into Use & Validation)* |

---

## 📅 Hard Deadlines & Calendar (`Eastern Time`)

- **Aug 1, 2026:** Originality window opened (`100%` of project content created specifically for the 2027 Challenge).
- **Dec 18, 2026 (`5:00 PM ET`):** **HARD CUTOFF — Team Registration** *(also CCSD's last school day before Winter Break Dec 21–Jan 1; unregistered teams cannot submit).*
- **Dec 23, 2026 (`5:00 PM ET` / `2:00 PM PT`):** **HARD CUTOFF — State Project Submission** (single PDF `<= 30 MB`, `<= 10` body pages + Title Page, `>= 12-pt` font + public no-password video link on Title Page). Target buffered upload **Dec 22**.
- **Feb 15, 2027:** State Champions announced.
- **Mar 4 – Apr 8, 2027:** Regional Level Judging & **live virtual Q&A** (Georgia = **Southeast** region; 3-week post-State progress sprint).
- **Apr 20, 2027:** Regional Champions announced.
- **Jun 6 – Jun 9, 2027:** **National Championship Finals** (Washington, D.C.; requires fully tested tool, Poster, User Guide, and Marketing Plan).
