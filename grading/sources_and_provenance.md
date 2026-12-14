# Sources & Provenance Log

**Compiled:** `2026-12-14`  
**Purpose:** Ground `grading/` in verified official ORISE/ORAU 2027 Presidential SI Challenge documentation while explicitly separating verified official facts from project-specific engineering translations.

---

## 1. Verified Primary Official Sources

| Source | URL | Verified Facts Extracted |
| :--- | :--- | :--- |
| **ORISE Presidential SI Challenge Portal** | `https://orise.orau.gov/si-challenge/index.html` | Program governance (federal agencies + ORISE/ORAU), 2027 timeline (State Feb 15, Regional Mar 4–Apr 8, Regional Champions Apr 20, National Finals Jun 6–9 in Washington, D.C.), 5 geographic regions (Southeast for Georgia), help desk `AI.Challenge@science.doe.gov`. |
| **ORISE Requirements & Deliverables** | `https://orise.orau.gov/si-challenge/requirements.html` | Single PDF (`<= 30 MB`, `<= 10` body pages + 1 Title Page, `>= 12-pt` font); 9 Trailblazer sections (`Title Page`, `Summary <= 1 pg`, `Objective`, `Solution`, `Research Supporting the Novel Approach`, `Safety`, `Learning Achievements`, `Next Steps`, `References & Acknowledgements`); Video (`<= 4:00`, `<= 300 MB`, no password, horizontal if phone, credits inside `4:00`). |
| **ORISE Official Rules & Forms** | `https://orise.orau.gov/si-challenge/rules.html` | Dec 18, 2026 (`5:00 PM ET`) registration cutoff; Dec 23, 2026 (`5:00 PM ET` / `2:00 PM PT`) submission cutoff; 100% original content created post-Aug 1, 2026; solo entry requires teacher Team Leader (`>= 21`) from student's own school; Youth + Adult consent forms; mandatory tool/AI/source citations; disqualification for non-disclosure or plagiarism. |
| **ORISE Resources & Scoring Guides** | `https://orise.orau.gov/si-challenge/resources.html` | Official Guidebook PDF (pp. 17–23 cover PDF structure); **Trailblazer 100-pt rubric** (`SI Solution` 20 [2nd tie-break], `Use and Validation of SI Concepts` 20, `Research Supporting Novelty` 15 [1st tie-break], `Process and Learning` 15, `Objective Definition and Relevance` 10, `Safety` 10, `Video Quality` 10); Pre-Scoring Eligibility Gatekeepers (`Originality and Creativity`, `National Reach`); Regional 3-week sprint + Q&A; National Poster, User Guide, and Marketing Plan. |

---

## 2. Secondary / Cross-Check Sources

- **White House Challenge Announcements (`whitehouse.gov`)**: Confirmed federal program framing, PDF/video deliverable alignment, and responsible AI disclosure mandate.
- **Third-Party Guides (`novaschool.ai`, `modernagecoders.com`, `imasterly.com`, `luchistudio.com`, `lindyhoc.com`)**: Cross-checked Trailblazer vs. Standard Track point weighting shift (`Use and Validation of SI Concepts` elevated from `10` to `20` pts in Trailblazer), Dec 18 / Dec 23 deadlines, and Certification of Originality AI-transparency expectations.
- **Internal Repo & Notion Sync (`docs/student_decisions.md`, Notion Page `42acfb8e-8956-8101-a1a0-e4a6b0dfa9f4`)**: Aligned repo deadlines, CCSD Winter Break calendar (`Dec 21–Jan 1`), i-Grad solo Team Leader compliance, and Dec 21 cold-read rubric audit plan.

---

## 3. Epistemic Transparency & Pre-Submission Verification To-Do

> [!IMPORTANT]
> **Raw Downloadable PDFs Not Directly Fetched via Terminal:**  
> All rubric category weights, tie-breakers, eligibility gates, section requirements, and deadlines in `grading/` are verified from `orise.orau.gov/si-challenge` search indexing. However, `curl` from WSL2 did not retrieve the raw HTML/PDF binaries from `orise.orau.gov/si-challenge/resources.html`.  
>
> **Action Before Dec 21 Cold-Read Audit (Jonah / Team Leader):**
> 1. Open `https://orise.orau.gov/si-challenge/resources.html` in a browser and download the official **2027 Guidebook PDF** (especially **pp. 17–23**) and the **High School Trailblazer Track Scoring Guide PDF**.
> 2. Spot-check the exact sub-band point descriptors (e.g., Exemplary / Proficient / Developing cutoffs inside each of the 7 criteria) and confirm no late-December ORISE addendum altered page limits, tie-breakers, or section titles.
> 3. Optionally drop those official downloaded PDFs into `grading/` locally (without committing copyrighted third-party PDFs if unintended) for the final Dec 21 two-pass cold-read audit.
