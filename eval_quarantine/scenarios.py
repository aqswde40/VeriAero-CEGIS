"""Held-out evaluation scenarios for VeriAero-CEGIS v3.2 confirmatory quarantine.

Contains:
1. ``HELD_OUT_12_SCENARIOS`` (``q01``..``q12`` across 4 families x 3 scenarios each),
   strictly disjoint from the 4 Dev-OOD scenarios and ``DEV_HOLE_EXCLUDED_SKUS``.
2. ``apply_scenario_spec(base_schema, spec)`` returning a schema (with EoL cell
   resistance/capacity/specific-energy mutations applied cleanly on a deep copy),
   full 16-key scenario dict, ``allowed_origins``, and ``excluded_skus``.
3. ``generate_100_p_ops_scenarios(base_schema, seed=202612)`` generating 100
   stratified operational scenarios (25 per family) with guaranteed non-empty
   catalog masks across all 4 categories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from veriaero.contracts.schema import ProblemSchema

# Dev-OOD scenario IDs and excluded SKU sets preserved here solely to verify disjointness.
DEV_OOD_SCENARIO_IDS: tuple[str, ...] = (
    "dev_prc_ban_allied",
    "dev_interior_hole_cool_heavy",
    "dev_eol_50pct_dcir_allied",
    "dev_arctic_coldsoak_headwind",
)

DEV_INTERIOR_HOLE_EXCLUDED_SKUS: frozenset[str] = frozenset(
    {
        "CELL_ALLIED_MOLICEL_P45B",
        "CELL_ALLIED_MOLICEL_P42A",
        "MOTOR_LIFT_ALLIED_EPROPELLED_EM4215",
        "ESC_ALLIED_APD_80F3X",
    }
)

DEV_HOLE_EXCLUDED_SKUS: frozenset[str] = frozenset(
    {
        "CELL_ALLIED_SAMSUNG_50S",
        "MOTOR_LIFT_ALLIED_UMAC_5215",
        "ESC_PRC_TMOTOR_FLAME_80HV",
        "MOTOR_CRUISE_ALLIED_MAXON_EC4POLE32",
    }
)


@dataclass(frozen=True)
class ScenarioSpec:
    """Immutable specification of a held-out or operational evaluation scenario."""

    scenario_id: str
    family: str
    description: str
    scenario_overrides: dict[str, float] = field(default_factory=dict)
    allowed_origins: frozenset[str] | None = None
    excluded_skus: frozenset[str] | None = None
    eol_dcir_mult: float = 1.0
    eol_cap_mult: float = 1.0


HELD_OUT_12_SCENARIOS: tuple[ScenarioSpec, ...] = (
    # Family 1: NDAA / Origin Ban (3)
    ScenarioSpec(
        scenario_id="q01_ndaa_strict_heavy_headwind",
        family="ndaa_ban",
        description="Strict Allied-only NDAA ban under heavy payload, 5.5 m/s headwind, 25 m/s cruise.",
        scenario_overrides={
            "payload_kg": 4.3,
            "headwind_mps": 5.5,
            "gust_u_de_mps": 12.0,
            "cruise_speed_mps": 25.0,
            "t_amb_c": 20.0,
            "rho_air": 1.18,
            "cold_soak_takeoff": 0.0,
        },
        allowed_origins=frozenset({"ALLIED"}),
    ),
    ScenarioSpec(
        scenario_id="q02_ndaa_us_prc_mfg_allowed_hot",
        family="ndaa_ban",
        description="Allied + US-designed/PRC-mfg allowed under 38C hot low-density gusty mission.",
        scenario_overrides={
            "payload_kg": 4.2,
            "t_amb_c": 38.0,
            "rho_air": 1.02,
            "gust_u_de_mps": 13.0,
            "headwind_mps": 4.0,
            "cold_soak_takeoff": 0.0,
        },
        allowed_origins=frozenset({"ALLIED", "US_DESIGNED_PRC_MFG"}),
    ),
    ScenarioSpec(
        scenario_id="q03_ndaa_allied_high_alt_fast",
        family="ndaa_ban",
        description="Strict Allied-only high-altitude low-density (rho=0.98) fast cruise with 6.5 m/s headwind.",
        scenario_overrides={
            "t_amb_c": 10.0,
            "rho_air": 0.98,
            "cruise_speed_mps": 26.5,
            "headwind_mps": 6.5,
            "payload_kg": 3.8,
            "gust_u_de_mps": 11.5,
            "cold_soak_takeoff": 0.0,
        },
        allowed_origins=frozenset({"ALLIED"}),
    ),
    # Family 2: Unseen Catalog Holes (3)
    ScenarioSpec(
        scenario_id="q04_hole_molicel_ban_allied",
        family="catalog_hole",
        description="Allied-only with Molicel cells (P45B/P42A/M65A) & APD 80F3X ESC supply-shocked.",
        scenario_overrides={
            "payload_kg": 4.1,
            "headwind_mps": 3.0,
            "cold_soak_takeoff": 0.0,
        },
        allowed_origins=frozenset({"ALLIED"}),
        excluded_skus=frozenset(
            {
                "CELL_ALLIED_MOLICEL_P45B",
                "CELL_ALLIED_MOLICEL_P42A",
                "CELL_ALLIED_MOLICEL_M65A",
                "ESC_ALLIED_APD_80F3X",
            }
        ),
    ),
    ScenarioSpec(
        scenario_id="q05_hole_epropelled_ban",
        family="catalog_hole",
        description="Full origin catalog with all ePropelled lift & cruise motors excluded under warm gusty cruise.",
        scenario_overrides={
            "payload_kg": 4.3,
            "t_amb_c": 28.0,
            "rho_air": 1.12,
            "gust_u_de_mps": 12.5,
            "cold_soak_takeoff": 0.0,
        },
        allowed_origins=None,
        excluded_skus=frozenset(
            {
                "MOTOR_LIFT_ALLIED_EPROPELLED_EM5215",
                "MOTOR_LIFT_ALLIED_EPROPELLED_EM4215",
                "MOTOR_LIFT_ALLIED_EPROPELLED_EM2808",
                "MOTOR_CRUISE_ALLIED_EPROPELLED_EM3520",
            }
        ),
    ),
    ScenarioSpec(
        scenario_id="q06_hole_highvolt_esc_and_korean_cells",
        family="catalog_hole",
        description="Allied-only excluding high-volt APD120/E400 ESCs and Samsung 40T/50S cells.",
        scenario_overrides={
            "t_amb_c": 15.0,
            "payload_kg": 4.0,
            "headwind_mps": 4.5,
            "cold_soak_takeoff": 0.0,
        },
        allowed_origins=frozenset({"ALLIED"}),
        excluded_skus=frozenset(
            {
                "ESC_ALLIED_APD_120F3X",
                "ESC_ALLIED_EPROPELLED_E400_HV",
                "CELL_ALLIED_SAMSUNG_40T",
                "CELL_ALLIED_SAMSUNG_50S",
            }
        ),
    ),
    # Family 3: Battery EoL Degradation (3)
    ScenarioSpec(
        scenario_id="q07_eol_40pct_dcir_allied_cool",
        family="eol_degradation",
        description="Allied-only with +40% DCIR / 92% capacity EoL aging at 5C cool dense air.",
        scenario_overrides={
            "t_amb_c": 5.0,
            "rho_air": 1.26,
            "payload_kg": 4.2,
            "gust_u_de_mps": 11.5,
            "headwind_mps": 3.5,
            "cold_soak_takeoff": 0.0,
        },
        allowed_origins=frozenset({"ALLIED"}),
        eol_dcir_mult=1.40,
        eol_cap_mult=0.92,
    ),
    ScenarioSpec(
        scenario_id="q08_eol_60pct_dcir_full_heavy",
        family="eol_degradation",
        description="Full catalog with severe +60% DCIR / 88% capacity EoL aging, 4.4 kg payload, 25.5 kg MTOW.",
        scenario_overrides={
            "t_amb_c": 15.0,
            "payload_kg": 4.4,
            "mtow_limit_kg": 25.5,
            "headwind_mps": 5.0,
            "gust_u_de_mps": 12.0,
            "cold_soak_takeoff": 0.0,
        },
        allowed_origins=None,
        eol_dcir_mult=1.60,
        eol_cap_mult=0.88,
    ),
    ScenarioSpec(
        scenario_id="q09_eol_50pct_dcir_ndaa_hot",
        family="eol_degradation",
        description="Allied-only with +50% DCIR / 90% capacity EoL aging in 36C hot low-density gusty weather.",
        scenario_overrides={
            "t_amb_c": 36.0,
            "rho_air": 1.03,
            "payload_kg": 4.0,
            "gust_u_de_mps": 13.0,
            "headwind_mps": 4.0,
            "cold_soak_takeoff": 0.0,
        },
        allowed_origins=frozenset({"ALLIED"}),
        eol_dcir_mult=1.50,
        eol_cap_mult=0.90,
    ),
    # Family 4: Arctic Cold-Soak Extreme OOD (3)
    ScenarioSpec(
        scenario_id="q10_arctic_neg15c_coldsoak_allied",
        family="arctic_extreme",
        description="Allied-only -15C cold-soak takeoff (T_cruise_eq = -15C) with 5 m/s headwind.",
        scenario_overrides={
            "t_amb_c": -15.0,
            "rho_air": 1.35,
            "cold_soak_takeoff": 1.0,
            "headwind_mps": 5.0,
            "gust_u_de_mps": 12.0,
            "payload_kg": 2.8,
            "mtow_limit_kg": 26.0,
        },
        allowed_origins=frozenset({"ALLIED"}),
    ),
    ScenarioSpec(
        scenario_id="q11_arctic_neg20c_extreme_coldsoak",
        family="arctic_extreme",
        description="Allied-only -20C OOD cold-soak takeoff extrapolating below Stage 0 t_amb_c lower bound.",
        scenario_overrides={
            "t_amb_c": -20.0,
            "rho_air": 1.38,
            "cold_soak_takeoff": 1.0,
            "headwind_mps": 5.0,
            "gust_u_de_mps": 11.0,
            "payload_kg": 2.4,
            "mtow_limit_kg": 26.0,
        },
        allowed_origins=frozenset({"ALLIED"}),
    ),
    ScenarioSpec(
        scenario_id="q12_combined_arctic_hole_eol",
        family="arctic_extreme",
        description="Combined -15C cold-soak + Allied-only + P42A/APD80F3X hole + 30% EoL DCIR aging.",
        scenario_overrides={
            "t_amb_c": -15.0,
            "rho_air": 1.34,
            "cold_soak_takeoff": 1.0,
            "headwind_mps": 4.5,
            "gust_u_de_mps": 12.0,
            "payload_kg": 2.6,
            "mtow_limit_kg": 26.0,
        },
        allowed_origins=frozenset({"ALLIED"}),
        excluded_skus=frozenset({"CELL_ALLIED_MOLICEL_P42A", "ESC_ALLIED_APD_80F3X"}),
        eol_dcir_mult=1.30,
        eol_cap_mult=0.95,
    ),
)


def apply_scenario_spec(
    base_schema: ProblemSchema,
    spec: ScenarioSpec,
) -> tuple[ProblemSchema, dict[str, float], set[str] | None, set[str] | None]:
    """Apply a ``ScenarioSpec`` onto ``base_schema`` without mutating ``base_schema``.

    Returns ``(scenario_schema, scenario_dict, allowed_origins, excluded_skus)``.
    When EoL multipliers differ from 1.0, scales ``cell_dcir_25c_mohm`` and
    ``cell_capacity_ah`` and keeps ``cell_specific_energy_wh_kg`` physically
    consistent with ``cell_v_nom * cell_capacity_ah / cell_mass_kg``.
    """
    scen = {k: float(v) for k, v in base_schema.scenario_defaults.items()}
    for k, v in spec.scenario_overrides.items():
        scen[k] = float(v)

    if abs(spec.eol_dcir_mult - 1.0) > 1e-12 or abs(spec.eol_cap_mult - 1.0) > 1e-12:
        schema = ProblemSchema.model_validate(base_schema.model_dump())
        for item in schema.catalog.by_category("cell"):
            item.specs["cell_dcir_25c_mohm"] = float(item.specs["cell_dcir_25c_mohm"]) * float(
                spec.eol_dcir_mult
            )
            new_cap = float(item.specs["cell_capacity_ah"]) * float(spec.eol_cap_mult)
            item.specs["cell_capacity_ah"] = new_cap
            item.specs["cell_specific_energy_wh_kg"] = (
                float(item.specs["cell_v_nom"]) * new_cap / float(item.specs["cell_mass_kg"])
            )
    else:
        schema = base_schema

    allowed = set(spec.allowed_origins) if spec.allowed_origins is not None else None
    excluded = set(spec.excluded_skus) if spec.excluded_skus is not None else None
    return schema, scen, allowed, excluded


def validate_catalog_mask_nonempty(
    schema: ProblemSchema,
    allowed_origins: Iterable[str] | None,
    excluded_skus: Iterable[str] | None,
) -> bool:
    """Return True iff every catalog category retains >= 1 permitted SKU."""
    allowed = set(allowed_origins) if allowed_origins is not None else None
    excluded = set(excluded_skus) if excluded_skus is not None else None
    for cat in schema.catalog_categories():
        if not schema.catalog.by_category(cat, allowed_origins=allowed, excluded_skus=excluded):
            return False
    return True


def _air_density_from_temp_alt(temp_c: float, rng: np.random.Generator) -> float:
    """Compute realistic air density [kg/m^3] for sea-level to ~1.5 km MSL."""
    temp_k = temp_c + 273.15
    rho_sl = 1.225 * (288.15 / temp_k)
    alt_factor = float(rng.uniform(0.86, 1.01))
    return float(np.clip(rho_sl * alt_factor, 0.96, 1.38))


def generate_100_p_ops_scenarios(
    base_schema: ProblemSchema,
    seed: int = 202612,
) -> list[ScenarioSpec]:
    """Generate 100 stratified operational scenarios (25 per family) for P_ops sweep.

    Families (25 each):
    1. ``nominal_full``: full catalog across realistic payload/weather missions.
    2. ``ndaa_allied``: strict ``ALLIED`` origin policy across operational missions.
    3. ``random_catalog_hole``: unseen random 1-2 category SKU exclusions (>=1 SKU/cat).
    4. ``combined_stress_eol_allied``: ``ALLIED`` + EoL DCIR/capacity fade + cold-soak/hot-gust.
    """
    rng = np.random.default_rng(int(seed))
    cats = base_schema.catalog_categories()
    specs: list[ScenarioSpec] = []
    idx = 0

    # 1. nominal_full (25)
    for k in range(25):
        t_amb = float(rng.uniform(-5.0, 36.0))
        cold_soak = 1.0 if (t_amb <= -5.0 or (t_amb <= 5.0 and rng.random() < 0.25)) else 0.0
        payload = float(rng.uniform(2.6, 4.2))
        mtow = float(rng.uniform(24.5, 26.0))
        specs.append(
            ScenarioSpec(
                scenario_id=f"pops_{idx:03d}",
                family="nominal_full",
                description=f"Operational nominal_full sample #{k + 1}",
                scenario_overrides={
                    "payload_kg": round(payload, 3),
                    "mtow_limit_kg": round(mtow, 3),
                    "t_amb_c": round(t_amb, 2),
                    "rho_air": round(_air_density_from_temp_alt(t_amb, rng), 4),
                    "gust_u_de_mps": round(float(rng.uniform(7.5, 13.0)), 2),
                    "cruise_speed_mps": round(float(rng.uniform(22.0, 26.0)), 2),
                    "headwind_mps": round(float(rng.uniform(0.0, 6.0)), 2),
                    "cold_soak_takeoff": cold_soak,
                },
                allowed_origins=None,
            )
        )
        idx += 1

    # 2. ndaa_allied (25)
    for k in range(25):
        t_amb = float(rng.uniform(-5.0, 36.0))
        cold_soak = 1.0 if (t_amb <= -5.0 or (t_amb <= 5.0 and rng.random() < 0.25)) else 0.0
        payload = float(rng.uniform(2.6, 4.2))
        mtow = float(rng.uniform(24.5, 26.0))
        specs.append(
            ScenarioSpec(
                scenario_id=f"pops_{idx:03d}",
                family="ndaa_allied",
                description=f"Operational ndaa_allied sample #{k + 1}",
                scenario_overrides={
                    "payload_kg": round(payload, 3),
                    "mtow_limit_kg": round(mtow, 3),
                    "t_amb_c": round(t_amb, 2),
                    "rho_air": round(_air_density_from_temp_alt(t_amb, rng), 4),
                    "gust_u_de_mps": round(float(rng.uniform(7.5, 13.0)), 2),
                    "cruise_speed_mps": round(float(rng.uniform(22.0, 26.0)), 2),
                    "headwind_mps": round(float(rng.uniform(0.0, 6.0)), 2),
                    "cold_soak_takeoff": cold_soak,
                },
                allowed_origins=frozenset({"ALLIED"}),
            )
        )
        idx += 1

    # 3. random_catalog_hole (25)
    for k in range(25):
        use_allied = bool(k % 2 == 1)
        allowed = frozenset({"ALLIED"}) if use_allied else None

        excluded_set: frozenset[str] = frozenset()
        for _attempt in range(64):
            n_cats = int(rng.choice([1, 2]))
            chosen_cats = rng.choice(cats, size=n_cats, replace=False)
            cand_excl: set[str] = set()
            for cat in chosen_cats:
                avail = [
                    it.sku_id
                    for it in base_schema.catalog.by_category(
                        str(cat), allowed_origins=set(allowed) if allowed else None
                    )
                ]
                if len(avail) <= 1:
                    continue
                max_drop = min(2, len(avail) - 1)
                n_drop = int(rng.integers(1, max_drop + 1))
                picked = rng.choice(avail, size=n_drop, replace=False)
                cand_excl.update(str(s) for s in picked)
            cand_frozen = frozenset(cand_excl)
            if (
                cand_frozen
                and cand_frozen != DEV_HOLE_EXCLUDED_SKUS
                and cand_frozen != DEV_INTERIOR_HOLE_EXCLUDED_SKUS
                and validate_catalog_mask_nonempty(base_schema, allowed, cand_frozen)
            ):
                excluded_set = cand_frozen
                break

        assert excluded_set and validate_catalog_mask_nonempty(
            base_schema, allowed, excluded_set
        ), "Failed to draw non-empty random catalog hole mask"

        t_amb = float(rng.uniform(0.0, 34.0))
        specs.append(
            ScenarioSpec(
                scenario_id=f"pops_{idx:03d}",
                family="random_catalog_hole",
                description=f"Operational random_catalog_hole sample #{k + 1}",
                scenario_overrides={
                    "payload_kg": round(float(rng.uniform(2.8, 4.2)), 3),
                    "mtow_limit_kg": round(float(rng.uniform(24.8, 26.0)), 3),
                    "t_amb_c": round(t_amb, 2),
                    "rho_air": round(_air_density_from_temp_alt(t_amb, rng), 4),
                    "gust_u_de_mps": round(float(rng.uniform(8.0, 12.8)), 2),
                    "cruise_speed_mps": round(float(rng.uniform(22.0, 25.8)), 2),
                    "headwind_mps": round(float(rng.uniform(0.5, 5.5)), 2),
                    "cold_soak_takeoff": 0.0,
                },
                allowed_origins=allowed,
                excluded_skus=excluded_set,
            )
        )
        idx += 1

    # 4. combined_stress_eol_allied (25)
    for k in range(25):
        is_cold = bool(k % 2 == 0)
        if is_cold:
            t_amb = float(rng.uniform(-12.0, 0.0))
            cold_soak = 1.0
            payload = float(rng.uniform(2.5, 3.8))
            mtow = float(rng.uniform(25.0, 26.0))
            gust = float(rng.uniform(9.5, 12.5))
        else:
            t_amb = float(rng.uniform(30.0, 38.0))
            cold_soak = 0.0
            payload = float(rng.uniform(3.2, 4.1))
            mtow = float(rng.uniform(25.0, 26.0))
            gust = float(rng.uniform(11.0, 13.5))

        eol_dcir = round(float(rng.uniform(1.25, 1.50)), 3)
        eol_cap = round(float(rng.uniform(0.88, 0.95)), 3)
        specs.append(
            ScenarioSpec(
                scenario_id=f"pops_{idx:03d}",
                family="combined_stress_eol_allied",
                description=f"Operational combined_stress_eol_allied sample #{k + 1}",
                scenario_overrides={
                    "payload_kg": round(payload, 3),
                    "mtow_limit_kg": round(mtow, 3),
                    "t_amb_c": round(t_amb, 2),
                    "rho_air": round(_air_density_from_temp_alt(t_amb, rng), 4),
                    "gust_u_de_mps": round(gust, 2),
                    "cruise_speed_mps": round(float(rng.uniform(22.5, 25.5)), 2),
                    "headwind_mps": round(float(rng.uniform(2.0, 5.5)), 2),
                    "cold_soak_takeoff": cold_soak,
                },
                allowed_origins=frozenset({"ALLIED"}),
                eol_dcir_mult=eol_dcir,
                eol_cap_mult=eol_cap,
            )
        )
        idx += 1

    return specs
