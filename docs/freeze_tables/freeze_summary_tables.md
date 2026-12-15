# VeriAero-CEGIS v3.2 — Technical Freeze Verification Tables

Generated programmatically from immutable JSON outputs (zero hand-typed numbers).

## Provenance & Input Artifact Digests

| Artifact | Host | Git SHA | Captured (UTC) | SHA-256 (16-hex) |
| :--- | :--- | :--- | :--- | :--- |
| `cegis` | `C2-WSL2` | `1cfe8d1` | `2026-12-14T21:31:19.698070+00:00` | `c46e5088f6aa0165` |
| `ablation` | `C2-WSL2` | `e757c78` | `2026-12-15T00:24:12.569608+00:00` | `302dce065ac60068` |
| `pops` | `C2-WSL2` | `e757c78` | `2026-12-15T01:14:42.866044+00:00` | `98593dc1a8b26a24` |
| `stats` | `C2-WSL2` | `e757c78` | `2026-12-15T02:09:05.573114+00:00` | `5a2912c5ae09905f` |
| `su2` | `C2-WSL2` | `e757c78` | `2026-12-15T02:09:14.649114+00:00` | `7b8757a4d5063ddc` |

## 1. Confirmatory 5-Arm Ablation Summary (`n = 12` Scenarios)

| Arm | HV Mean +/- SD | HV Median (IQR) | Mean Feasible | Mean Unique BOMs | Mean Best Range (km) | Unresolved (%) | Mean Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: Fixed BOM** | 13,476.9 +/- 7,485.6 | 10,318.5 (6,911.6) | 23.7 | 1.0 | 129.5 | 12.8% | 127.5 |
| **Arm 2: Stage C Only** | 21,201.1 +/- 12,017.0 | 20,926.0 (11,373.7) | 69.6 | 56.8 | 169.1 | 16.8% | 154.5 |
| **Arm 3a: Cold TuRBO** | 42,682.6 +/- 28,409.2 | 34,768.4 (13,136.2) | 64.2 | 57.2 | 216.3 | 12.1% | 232.7 |
| **Arm 3b: Corpus Ret.** | 44,741.1 +/- 26,340.3 | 40,172.7 (14,920.5) | 78.8 | 67.9 | 205.1 | 12.8% | 257.2 |
| **Arm 4: VeriAero-CEGIS** | 48,111.8 +/- 26,461.2 | 43,251.9 (14,210.8) | 82.2 | 71.3 | 213.2 | 11.2% | 247.9 |

### 1b. Paired Nonparametric Tests (`Arm 4` vs Comparators, Holm-Bonferroni FWER)

| Metric | Comparator | Median Diff | Hodges-Lehmann | 95% Boot CI | Rank-Biserial | Wilcoxon p | Sign p | Holm p | Sig |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hypervolume` | Arm 1 | +30319.90 | +30823.89 | [+23381.9, +40666.8] | +1.000 | 4.88e-04 | 4.88e-04 | 0.0020 | `**` |
| `hypervolume` | Arm 2 | +22855.15 | +23873.95 | [+17400.8, +29970.8] | +1.000 | 4.88e-04 | 4.88e-04 | 0.0020 | `**` |
| `hypervolume` | Arm 3a | +4129.49 | +4814.30 | [+460.1, +11961.5] | +0.744 | 0.0210 | 0.1460 | 0.0420 | `*` |
| `hypervolume` | Arm 3b | +2937.72 | +3547.08 | [-13.8, +7534.5] | +0.641 | 0.0522 | 0.1460 | 0.0522 | `ns` |
| `feasible_count` | Arm 1 | +61.00 | +59.50 | [+53.5, +63.0] | +1.000 | 4.88e-04 | 4.88e-04 | 0.0020 | `**` |
| `feasible_count` | Arm 2 | +7.50 | +7.75 | [+5.0, +11.5] | +0.970 | 0.0020 | 0.0117 | 0.0039 | `**` |
| `feasible_count` | Arm 3a | +16.50 | +16.75 | [+11.5, +22.0] | +1.000 | 4.88e-04 | 4.88e-04 | 0.0020 | `**` |
| `feasible_count` | Arm 3b | +2.00 | +2.75 | [+1.0, +7.5] | +0.667 | 0.0415 | 0.0386 | 0.0415 | `*` |
| `unique_feasible_boms` | Arm 1 | +75.50 | +72.00 | [+63.0, +78.0] | +1.000 | 4.88e-04 | 4.88e-04 | 0.0020 | `**` |
| `unique_feasible_boms` | Arm 2 | +11.50 | +12.00 | [+4.5, +20.5] | +1.000 | 9.77e-04 | 9.77e-04 | 0.0020 | `**` |
| `unique_feasible_boms` | Arm 3a | +14.50 | +14.50 | [+12.0, +17.0] | +1.000 | 4.88e-04 | 4.88e-04 | 0.0020 | `**` |
| `unique_feasible_boms` | Arm 3b | +2.00 | +2.75 | [-2.0, +8.0] | +0.397 | 0.2417 | 0.7744 | 0.2417 | `ns` |
| `best_range_km` | Arm 1 | +96.99 | +87.34 | [+62.9, +112.1] | +1.000 | 4.88e-04 | 4.88e-04 | 0.0020 | `**` |
| `best_range_km` | Arm 2 | +38.37 | +39.61 | [+34.7, +53.6] | +1.000 | 4.88e-04 | 4.88e-04 | 0.0020 | `**` |
| `best_range_km` | Arm 3a | +0.16 | +0.30 | [-11.1, +15.0] | +0.051 | 0.9097 | 1.0000 | 0.9097 | `ns` |
| `best_range_km` | Arm 3b | +6.38 | +8.48 | [-3.6, +27.2] | +0.308 | 0.3804 | 1.0000 | 0.7607 | `ns` |

## 2. Per-Scenario Hypervolume & Feasible Count Matrix

| Scenario | Family | Arm 1 HV (Feas) | Arm 2 HV (Feas) | Arm 3a HV (Feas) | Arm 3b HV (Feas) | Arm 4 HV (Feas) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `q01_ndaa_strict_heavy_headwind` | NDAA Ban | 9,197 (27) | 13,321 (82) | 34,516 (72) | 39,866 (88) | 40,210 (89) |
| `q02_ndaa_us_prc_mfg_allowed_hot` | NDAA Ban | 15,182 (25) | 26,313 (81) | 54,820 (76) | 51,639 (88) | 59,519 (86) |
| `q03_ndaa_allied_high_alt_fast` | NDAA Ban | 8,866 (30) | 19,830 (79) | 32,973 (75) | 36,317 (84) | 45,863 (86) |
| `q04_hole_molicel_ban_allied` | Catalog Hole | 18,962 (50) | 30,723 (85) | 44,065 (71) | 44,378 (86) | 42,452 (93) |
| `q05_hole_epropelled_ban` | Catalog Hole | 33,715 (35) | 49,765 (79) | 126,425 (68) | 120,812 (82) | 123,372 (84) |
| `q06_hole_highvolt_esc_and_korean_cells` | Catalog Hole | 13,163 (26) | 26,175 (86) | 41,980 (67) | 55,912 (85) | 59,227 (95) |
| `q07_eol_40pct_dcir_allied_cool` | EoL Degradation | 8,970 (26) | 15,340 (82) | 28,751 (68) | 31,899 (88) | 32,243 (90) |
| `q08_eol_60pct_dcir_full_heavy` | EoL Degradation | 9,004 (37) | 7,043 (88) | 13,534 (72) | 17,753 (87) | 24,942 (88) |
| `q09_eol_50pct_dcir_ndaa_hot` | EoL Degradation | 6,472 (25) | 3,903 (85) | 24,623 (73) | 23,884 (87) | 20,401 (84) |
| `q10_arctic_neg15c_coldsoak_allied` | Arctic Extreme | 17,880 (1) | 23,826 (53) | 43,946 (55) | 40,479 (65) | 47,506 (67) |
| `q11_arctic_neg20c_extreme_coldsoak` | Arctic Extreme | 11,440 (1) | 22,022 (29) | 31,536 (27) | 44,423 (50) | 44,051 (62) |
| `q12_combined_arctic_hole_eol` | Arctic Extreme | 8,872 (1) | 16,152 (6) | 35,020 (46) | 29,530 (55) | 37,553 (63) |

## 3. Tri-State `SolverStatus` & `BudgetLedger` Accounting

| Benchmark / Arm | Total Calls | `RESOLVED_PASS` | `RESOLVED_VIOLATION` | `UNRESOLVED_NUMERICAL` | Unresolved (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ablation n=12 — Arm 1 | 1200 | 284 | 762 | 154 | 12.83% |
| Ablation n=12 — Arm 2 | 1200 | 835 | 164 | 201 | 16.75% |
| Ablation n=12 — Arm 3a | 1200 | 770 | 285 | 145 | 12.08% |
| Ablation n=12 — Arm 3b | 1200 | 945 | 102 | 153 | 12.75% |
| Ablation n=12 — Arm 4 | 1200 | 987 | 79 | 134 | 11.17% |
| P_ops 100 — Arm 1 | 300 | 251 | 15 | 34 | 11.33% |
| P_ops 100 — Arm 2 | 300 | 246 | 8 | 46 | 15.33% |
| P_ops 100 — Arm 3b | 300 | 252 | 7 | 41 | 13.67% |
| P_ops 100 — Arm 4 | 300 | 256 | 1 | 43 | 14.33% |
| Tier-H2 SU2 Finalist Audit | 24 | 1 | 0 | 23 | 95.83% |

## 4. `100`-Scenario Operational Feasibility ($P_{\text{ops}}$) & McNemar Tests

| Arm | $P_{\text{ops}}$ Tier-L (95% Wilson CI) | $P_{\text{ops}}$ Tier-H1 (95% Wilson CI) | Combined Stress Eol Allied (L / H1) | NDAA Allied (L / H1) | Nominal Full (L / H1) | Random Catalog Hole (L / H1) | Median Wall (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: Fixed BOM** | 97.0% [91.5, 99.0] | 97.0% [91.5, 99.0] | 88% / 88% | 100% / 100% | 100% / 100% | 100% / 100% | 6743.9 |
| **Arm 2: Stage C Only** | 98.0% [93.0, 99.4] | 97.0% [91.5, 99.0] | 92% / 88% | 100% / 100% | 100% / 100% | 100% / 100% | 6459.5 |
| **Arm 3b: Corpus Ret.** | 100.0% [96.3, 100.0] | 100.0% [96.3, 100.0] | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 5795.6 |
| **Arm 4: VeriAero-CEGIS** | 100.0% [96.3, 100.0] | 100.0% [96.3, 100.0] | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% | 6722.8 |

### 4b. Exact McNemar Tests (`Arm 4` vs Comparators on `n = 100` Scenarios)

| Tier | Comparator | Discordant (n01 / n10) | Delta (pp) | Exact McNemar p | Holm-Bonferroni p | Sig |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `tier_l` | Arm 1 | 3 / 0 | +3.0 | 0.2500 | 0.7500 | `ns` |
| `tier_l` | Arm 2 | 2 / 0 | +2.0 | 0.5000 | 1.0000 | `ns` |
| `tier_l` | Arm 3b | 0 / 0 | +0.0 | 1.0000 | 1.0000 | `ns` |
| `tier_h1` | Arm 1 | 3 / 0 | +3.0 | 0.2500 | 0.7500 | `ns` |
| `tier_h1` | Arm 2 | 3 / 0 | +3.0 | 0.2500 | 0.7500 | `ns` |
| `tier_h1` | Arm 3b | 0 / 0 | +0.0 | 1.0000 | 1.0000 | `ns` |

## 5. Tier-H2 `SU2 8.6.0` vs `XFoil` Finalist Audit & `CredibilityEvidenceCard`

- **Runs Audited:** `24` (`STRICT_PASS`: 0, `LSB_DAMPED_PASS`: 1, `UNRESOLVED_NUMERICAL`: 23) | **Mean $y^+$ Range:** `0.239` – `0.331` (gate `<= 1.5`) | **Median $|\Delta C_D|$ vs XFoil:** `8.48%`
- **NASA-STD-7009B `CredibilityEvidenceCard` Placards:** `GREEN`: 0, `AMBER`: 1, `RED`: 23 (Self-assessment ONLY — does NOT constitute NASA certification, FAA airworthiness approval, or a one-shot build guarantee.)

| Design ID | Scenario | Arm | Re | Mach | XFoil CD | SU2 CD | Delta CD (%) | y+ | Gate Tier | Placard | K_max_tilde |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `stageb_tr0_015_3034` | `q01_ndaa_strict_heavy_headwind` | Arm 4 | 4.90e5 | 0.073 | 0.00876 | 0.01052 | +20.15 | 0.329 | `UNRESOLVED_NUMERICAL` | `RED` | 0.018 |
| `stageb_tr2_034_5575` | `q02_ndaa_us_prc_mfg_allowed_hot` | Arm 4 | 3.38e5 | 0.071 | 0.01392 | 0.01225 | -12.02 | 0.283 | `UNRESOLVED_NUMERICAL` | `RED` | 0.004 |
| `stageb_tr3_007_3018` | `q03_ndaa_allied_high_alt_fast` | Arm 4 | 4.50e5 | 0.078 | 0.00904 | 0.00900 | -0.43 | 0.239 | `UNRESOLVED_NUMERICAL` | `RED` | 0.003 |
| `stageb_tr1_038_4218` | `q04_hole_molicel_ban_allied` | Arm 4 | 4.43e5 | 0.071 | 0.00835 | 0.00961 | +15.07 | 0.253 | `UNRESOLVED_NUMERICAL` | `RED` | 0.014 |
| `stageb_tr2_034_5575` | `q05_hole_epropelled_ban` | Arm 4 | 3.67e5 | 0.071 | 0.01007 | 0.00950 | -5.60 | 0.268 | `UNRESOLVED_NUMERICAL` | `RED` | 0.004 |
| `stageb_tr3_039_9567` | `q06_hole_highvolt_esc_and_korean_cells` | Arm 4 | 4.13e5 | 0.071 | 0.01138 | 0.01268 | +11.41 | 0.271 | `UNRESOLVED_NUMERICAL` | `RED` | 0.004 |
| `stageb_tr2_034_5575` | `q07_eol_40pct_dcir_allied_cool` | Arm 4 | 4.88e5 | 0.071 | 0.00816 | 0.00905 | +10.91 | 0.247 | `UNRESOLVED_NUMERICAL` | `RED` | 0.009 |
| `stageb_tr3_008_1183` | `q08_eol_60pct_dcir_full_heavy` | Arm 4 | 4.36e5 | 0.071 | 0.00942 | 0.00928 | -1.56 | 0.250 | `UNRESOLVED_NUMERICAL` | `RED` | 0.007 |
| `stageb_tr0_035_4661` | `q09_eol_50pct_dcir_ndaa_hot` | Arm 4 | 3.83e5 | 0.071 | 0.01115 | 0.01118 | +0.28 | 0.275 | `UNRESOLVED_NUMERICAL` | `RED` | 0.007 |
| `stageb_tr0_033_2569` | `q10_arctic_neg15c_coldsoak_allied` | Arm 4 | 4.47e5 | 0.071 | 0.01038 | 0.01128 | +8.60 | 0.313 | `UNRESOLVED_NUMERICAL` | `RED` | 0.004 |
| `stageb_tr2_010_5637` | `q11_arctic_neg20c_extreme_coldsoak` | Arm 4 | 4.98e5 | 0.071 | 0.00811 | 0.00945 | +16.57 | 0.273 | `UNRESOLVED_NUMERICAL` | `RED` | 0.005 |
| `stageb_tr0_037_4779` | `q12_combined_arctic_hole_eol` | Arm 4 | 4.49e5 | 0.071 | 0.01008 | 0.01218 | +20.86 | 0.268 | `UNRESOLVED_NUMERICAL` | `RED` | 0.004 |
| `stageb_tr2_033_2779` | `q01_ndaa_strict_heavy_headwind` | Arm 4 | 4.19e5 | 0.073 | 0.01129 | 0.01037 | -8.09 | 0.268 | `UNRESOLVED_NUMERICAL` | `RED` | 0.005 |
| `stageb_tr1_024_3625` | `q02_ndaa_us_prc_mfg_allowed_hot` | Arm 4 | 3.29e5 | 0.071 | 0.01297 | 0.01386 | +6.85 | 0.279 | `UNRESOLVED_NUMERICAL` | `RED` | 0.011 |
| `stageb_tr0_006_5235` | `q03_ndaa_allied_high_alt_fast` | Arm 4 | 3.80e5 | 0.078 | 0.01041 | 0.01031 | -0.98 | 0.250 | `UNRESOLVED_NUMERICAL` | `RED` | 0.013 |
| `stageb_tr1_003_0956` | `q04_hole_molicel_ban_allied` | Arm 4 | 4.19e5 | 0.071 | 0.00933 | 0.01053 | +12.86 | 0.290 | `UNRESOLVED_NUMERICAL` | `RED` | 0.026 |
| `stageb_tr3_016_8295` | `q05_hole_epropelled_ban` | Arm 4 | 3.55e5 | 0.071 | 0.01141 | 0.01124 | -1.55 | 0.280 | `LSB_DAMPED_PASS` | `AMBER` | 0.016 |
| `stageb_tr3_030_7191` | `q06_hole_highvolt_esc_and_korean_cells` | Arm 4 | 3.94e5 | 0.071 | 0.01065 | 0.01247 | +17.11 | 0.331 | `UNRESOLVED_NUMERICAL` | `RED` | 0.010 |
| `arm1_0087` | `q01_ndaa_strict_heavy_headwind` | Arm 1 | 5.91e5 | 0.073 | 0.00891 | 0.00985 | +10.56 | 0.248 | `UNRESOLVED_NUMERICAL` | `RED` | 0.015 |
| `arm2_c_179` | `q02_ndaa_us_prc_mfg_allowed_hot` | Arm 2 | 4.95e5 | 0.071 | 0.00971 | 0.00941 | -3.18 | 0.286 | `UNRESOLVED_NUMERICAL` | `RED` | 0.009 |
| `stageb_tr1_027_2417` | `q03_ndaa_allied_high_alt_fast` | Arm 3b | 4.89e5 | 0.078 | 0.00971 | 0.01052 | +8.36 | 0.253 | `UNRESOLVED_NUMERICAL` | `RED` | 0.003 |
| `arm1_0328` | `q04_hole_molicel_ban_allied` | Arm 1 | 4.89e5 | 0.071 | 0.01110 | 0.00917 | -17.33 | 0.287 | `UNRESOLVED_NUMERICAL` | `RED` | 0.005 |
| `arm2_c_284` | `q05_hole_epropelled_ban` | Arm 2 | 4.01e5 | 0.071 | 0.00993 | 0.01011 | +1.87 | 0.269 | `UNRESOLVED_NUMERICAL` | `RED` | 0.010 |
| `stageb_tr0_010_9638` | `q06_hole_highvolt_esc_and_korean_cells` | Arm 3b | 4.89e5 | 0.071 | 0.00934 | 0.00989 | +5.97 | 0.292 | `UNRESOLVED_NUMERICAL` | `RED` | 0.010 |

## 6. Stage C Dev-OOD CEGIS Retraining (`Pre-CEGIS` vs `Round 1` vs `Post-CEGIS`)

| Dev Regime | Pre-CEGIS Pass (%) | Round 1 Pass (%) | Post-CEGIS Pass (%) | Lift (pp) | Post Compat (%) | Post Median m_safe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev_nominal_full` | 86.0% | 80.0% | 88.0% | +2.0 | 96.0% | +0.352 |
| `dev_ndaa_allied` | 92.0% | 78.0% | 84.0% | -8.0 | 92.0% | +0.341 |
| `dev_interior_hole` | 86.0% | 88.0% | 90.0% | +4.0 | 96.0% | +0.383 |
| `dev_arctic_coldsoak_10c` | 10.0% | 26.0% | 38.0% | +28.0 | 88.0% | -0.081 |
| `dev_hot_high_gust` | 68.0% | 70.0% | 88.0% | +20.0 | 90.0% | +0.310 |

### 6b. CEGIS Round Harvest & Fine-Tune Summary

| Round | Total Rows | Pos / Neg | Arctic Pos / Neg | Falsifier (Tested / Surv / Fals / Unres) | Best Epoch | Best Val Loss | Wall (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 340 | 170 / 170 | 68 / 68 | 40 / 14 / 25 / 1 | 20 | 0.55674 | 8.2 |
| 2 | 350 | 175 / 175 | 70 / 70 | 24 / 6 / 17 / 1 | 10 | 0.62484 | 12.8 |

