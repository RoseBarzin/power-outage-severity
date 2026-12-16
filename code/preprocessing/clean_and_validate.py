"""Clean, normalize, deduplicate, and validate DOE Form OE-417 annual records."""

from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from code.preprocessing.eda_oe417 import (
    combine_datetime,
    load_yearly_raw_tables,
    parse_numeric_field,
)
from code.utils.config_loader import load_config
from code.utils.io_helpers import save_csv
from code.utils.logger import get_logger


def parse_area_metadata(
    area_text: Any,
    state_to_nerc: dict[str, str],
    utility_aliases: dict[str, str],
) -> dict[str, Any]:
    """Extract normalized US states, entity granularity, and fallback NERC region from Area Affected."""
    raw = str(area_text or "").replace("\xa0", " ").strip()
    norm_spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw).lower()

    # Match longer state names before shorter substrings so overlapping names do not shadow
    found_states: list[str] = []
    scan_text = norm_spaced
    for state in sorted(state_to_nerc.keys(), key=len, reverse=True):
        pattern = r"\b" + re.escape(state.lower()) + r"\b"
        if re.search(pattern, scan_text):
            found_states.append(state)
            scan_text = re.sub(pattern, " ", scan_text)

    if not found_states:
        for alias, mapped_state in utility_aliases.items():
            if alias in norm_spaced:
                found_states.append(mapped_state)
                break

    has_county_detail = int(("county" in norm_spaced) or ("parish" in norm_spaced))
    if has_county_detail:
        entity_type = "county_specified"
    elif found_states and not any(alias in norm_spaced for alias in utility_aliases):
        entity_type = "statewide_or_region"
    else:
        entity_type = "utility_or_rto"

    primary_state = found_states[0] if found_states else "UNKNOWN"
    inferred_nerc = state_to_nerc.get(primary_state, "UNKNOWN")
    if len({state_to_nerc.get(s, "UNKNOWN") for s in found_states}) > 1:
        inferred_nerc = state_to_nerc.get(primary_state, "MULTI")

    return {
        "area_affected_norm": " ".join(raw.lower().split()),
        "primary_state": primary_state,
        "states_list": "|".join(found_states) if found_states else "UNKNOWN",
        "num_states": len(found_states),
        "is_multi_state": int(len(found_states) > 1),
        "is_puerto_rico": int("Puerto Rico" in found_states),
        "has_county_detail": has_county_detail,
        "area_entity_type": entity_type,
        "inferred_nerc": inferred_nerc,
    }


def normalize_nerc_region(
    raw_nerc: Any,
    inferred_nerc: str,
    aliases: dict[str, str],
    nerc_to_interconnection: dict[str, str],
) -> tuple[str, str, int]:
    """Normalize NERC region and fall back to state-inferred NERC when column is absent."""
    # Fall back to the primary state's NERC region only when DOE's NERC column is missing/blank
    raw = str(raw_nerc or "").replace("\xa0", " ").strip()
    if not raw or raw.lower() in {"nan", "none", "unknown"}:
        primary = inferred_nerc if inferred_nerc in nerc_to_interconnection else "UNKNOWN"
        return primary, nerc_to_interconnection.get(primary, "Unknown"), 1

    parts = [p.strip() for p in re.split(r"[/,;]+", raw) if p.strip()]
    canonical_parts = [aliases.get(p, p) for p in parts]
    primary = canonical_parts[0] if canonical_parts else "UNKNOWN"
    if primary not in nerc_to_interconnection:
        primary = inferred_nerc if inferred_nerc in nerc_to_interconnection else "UNKNOWN"
    return primary, nerc_to_interconnection.get(primary, "Unknown"), 0


def parse_event_type_features(
    raw_event: Any,
    patterns: dict[str, list[str]],
    priority_order: list[str],
) -> dict[str, Any]:
    """Normalize messy OE-417 Event Type text into canonical flags and primary label."""
    raw = str(raw_event or "").replace("\xa0", " ").strip()
    has_comments = int("additional information/comments" in raw.lower())
    cleaned = re.sub(
        r"additional information/comments\s*\(limit\s*\d+\s*characters\)\s*:?",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*[-;/]+\s*", " | ", cleaned).strip(" |").lower()

    flags: dict[str, int] = {}
    for bucket, kw_list in patterns.items():
        flags[f"has_{bucket}"] = int(any(kw in cleaned for kw in kw_list))

    primary = "other_unknown"
    for bucket in priority_order:
        if flags.get(f"has_{bucket}", 0) == 1:
            primary = bucket
            break

    num_types = sum(flags.values())
    return {
        "event_type_raw_norm": " ".join(raw.lower().split()),
        "event_type_clean": cleaned if cleaned else "unknown",
        "primary_event_type": primary,
        "num_event_types": num_types if num_types > 0 else 1,
        "has_comments_suffix": has_comments,
        **flags,
    }


def validate_cleaned_schema(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Validate cleaned DOE OE-417 schema, timestamp integrity, and numeric bounds."""
    required_cols = [
        "source_year",
        "start_dt",
        "primary_event_type",
        "primary_nerc_region",
        "interconnection",
        cfg["target"]["target_col"],
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Cleaned dataset missing required columns: {missing_cols}")

    if df["start_dt"].isna().any():
        raise ValueError("Cleaned dataset contains unparsed start_dt values.")

    if ((df["cust_num"].dropna() < 0).any()) or ((df["mw_num"].dropna() < 0).any()):
        raise ValueError("Negative customer or demand loss values detected after cleaning.")

    allowed_targets = {0, 1}
    observed_targets = set(df[cfg["target"]["target_col"]].unique().tolist())
    if not observed_targets.issubset(allowed_targets):
        raise ValueError(f"Invalid target labels found: {observed_targets}")


def clean_and_validate_data(cfg: dict[str, Any]) -> pd.DataFrame:
    """Run full DOE OE-417 cleaning, imputation audit, deduplication, and validation."""
    logger = get_logger("clean_and_validate", cfg)
    summary_dir: Path = cfg["_resolved_paths"]["summary_dir"]
    clean_cfg = cfg["cleaning"]
    target_cfg = cfg["target"]
    unk_tokens = {str(t).lower() for t in cfg["eda"]["unknown_tokens"]}

    raw_df, _ = load_yearly_raw_tables(cfg, logger)
    n_loaded = len(raw_df)

    # 1. Parse raw impact numbers & datetimes
    raw_df["cust_num"], raw_df["cust_stat"] = parse_numeric_field(raw_df["customers_affected"], unk_tokens)
    raw_df["mw_num"], raw_df["mw_stat"] = parse_numeric_field(raw_df["demand_loss_mw"], unk_tokens)
    raw_df["start_dt"] = combine_datetime(raw_df["date_began"], raw_df["time_began"], unk_tokens)
    raw_df["end_dt"] = combine_datetime(raw_df["date_restored"], raw_df["time_restored"], unk_tokens)
    raw_df["duration_hours"] = (raw_df["end_dt"] - raw_df["start_dt"]).dt.total_seconds() / 3600.0

    # Check exact rows missing start_dt across raw files (before dropping)
    missing_start_df = raw_df[raw_df["start_dt"].isna()].copy()
    n_missing_start = int(len(missing_start_df))
    cust_thresh = float(target_cfg["major_customers_threshold"])
    mw_thresh = float(target_cfg["major_demand_mw_threshold"])
    n_missing_start_major = int(
        (
            (missing_start_df["cust_num"].fillna(-1) >= cust_thresh)
            | (missing_start_df["mw_num"].fillna(-1) >= mw_thresh)
        ).sum()
    )
    df = raw_df[raw_df["start_dt"].notna()].copy()
    df["start_dt_iso"] = df["start_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["start_date_iso"] = df["start_dt"].dt.strftime("%Y-%m-%d")

    # 2. Parse Area Affected -> States, Entity Type, State-Inferred NERC
    area_parsed = df["area_affected"].apply(
        lambda x: parse_area_metadata(x, clean_cfg["state_to_nerc"], clean_cfg["utility_area_aliases"])
    )
    area_df = pd.DataFrame(area_parsed.tolist(), index=df.index)
    df = pd.concat([df, area_df], axis=1)

    # 3. Parse messy Event Type strings
    et_parsed = df["event_type"].apply(
        lambda x: parse_event_type_features(x, cfg["event_type_patterns"] if "event_type_patterns" in cfg else clean_cfg["event_type_patterns"], clean_cfg["primary_event_priority"])
    ) if ("event_type_patterns" in cfg or "event_type_patterns" in clean_cfg) else None
    if et_parsed is None:
        raise KeyError("Missing `event_type_patterns` in config.yaml")
    et_df = pd.DataFrame(et_parsed.tolist(), index=df.index)
    df = pd.concat([df, et_df], axis=1)

    # 4. Exact deduplication (after normalizing text keys, keeping distinct reports)
    df["flag_exact_duplicate"] = df.duplicated(subset=clean_cfg["exact_duplicate_subset"], keep="first").astype(int)
    n_exact_dups = int(df["flag_exact_duplicate"].sum())
    df = df[df["flag_exact_duplicate"] == 0].copy()

    # Flag near-duplicates (same date + state from possibly separate utilities/updates)
    df["flag_same_day_state"] = df.duplicated(subset=clean_cfg["near_duplicate_subset"], keep=False).astype(int)
    n_same_day_state = int(df["flag_same_day_state"].sum())

    # 5. Flag sanity outliers (kept with binary threshold unaffected, clipped only in audit metrics)
    max_cust = float(clean_cfg["max_plausible_customers"])
    max_mw = float(clean_cfg["max_plausible_mw"])
    df["flag_cust_outlier"] = (df["cust_num"] > max_cust).astype(int)
    df["flag_mw_outlier"] = (df["mw_num"] > max_mw).astype(int)
    df["flag_neg_duration"] = (df["duration_hours"] < 0).astype(int)

    # 6. Normalize NERC Region & evaluate State->NERC lookup accuracy on 2020-2023
    nerc_results = [
        normalize_nerc_region(
            raw_n,
            inf_n,
            clean_cfg["nerc_canonical_aliases"],
            clean_cfg["nerc_to_interconnection"],
        )
        for raw_n, inf_n in zip(df.get("nerc_region", pd.Series(pd.NA, index=df.index)), df["inferred_nerc"])
    ]
    nerc_df = pd.DataFrame(
        nerc_results,
        columns=["primary_nerc_region", "interconnection", "is_nerc_imputed"],
        index=df.index,
    )
    df = pd.concat([df, nerc_df], axis=1)

    # Audit accuracy of state->NERC mapping on rows that originally had NERC Region (2020-2023)
    eval_nerc = df[(df["is_nerc_imputed"] == 0) & (df["inferred_nerc"] != "UNKNOWN")].copy()
    nerc_acc_rows = []
    if len(eval_nerc):
        exact_match = (eval_nerc["primary_nerc_region"] == eval_nerc["inferred_nerc"]).mean()
        inter_actual = eval_nerc["primary_nerc_region"].map(clean_cfg["nerc_to_interconnection"])
        inter_inferred = eval_nerc["inferred_nerc"].map(clean_cfg["nerc_to_interconnection"])
        inter_match = (inter_actual == inter_inferred).mean()
        nerc_acc_rows.append({
            "evaluated_rows_2020_2023": len(eval_nerc),
            "exact_nerc_match_pct": round(100.0 * exact_match, 2),
            "interconnection_match_pct": round(100.0 * inter_match, 2),
        })
    save_csv(pd.DataFrame(nerc_acc_rows), summary_dir / clean_cfg["nerc_accuracy_file"], logger=logger)

    # 7. Define target label: Major = 1 if cust >= 50,000 OR mw >= 300
    cust_thresh = float(target_cfg["major_customers_threshold"])
    mw_thresh = float(target_cfg["major_demand_mw_threshold"])
    df[target_cfg["target_col"]] = (
        (df["cust_num"].fillna(-1) >= cust_thresh) | (df["mw_num"].fillna(-1) >= mw_thresh)
    ).astype(int)

    # Sort chronologically so sequential incident_id assignment and temporal splitting stay deterministic
    df = df.sort_values(["start_dt", "source_year"]).reset_index(drop=True)
    df["incident_id"] = [f"OE417_{yr}_{idx:04d}" for idx, yr in enumerate(df["source_year"], start=1)]

    validate_cleaned_schema(df, cfg)

    # Cleaning summary audit CSV
    n_final = len(df)
    summary_records = [
        {"issue_or_step": "raw_records_with_valid_header", "count": n_loaded, "pct_of_loaded": 100.0, "action": "Loaded 2020-2025 DOE OE-417 workbooks (excluding footer lines)"},
        {"issue_or_step": "missing_start_date_dropped", "count": n_missing_start, "pct_of_loaded": round(100 * n_missing_start / n_loaded, 2), "action": f"Dropped August 2023 rows missing start_dt ({n_missing_start_major} major by impact)"},
        {"issue_or_step": "exact_duplicate_rows_removed", "count": n_exact_dups, "pct_of_loaded": round(100 * n_exact_dups / n_loaded, 2), "action": "Dropped identical repeat filings keeping first record"},
        {"issue_or_step": "same_day_same_state_filings", "count": n_same_day_state, "pct_of_loaded": round(100 * n_same_day_state / n_loaded, 2), "action": "Retained as separate utility filings & flagged for storm clustering"},
        {"issue_or_step": "extreme_customer_outliers_gt_20M", "count": int(df["flag_cust_outlier"].sum()), "pct_of_loaded": round(100 * int(df["flag_cust_outlier"].sum()) / n_loaded, 2), "action": "Flagged (e.g. 50M South Dakota typo); safe under binary >=50k threshold"},
        {"issue_or_step": "extreme_mw_outliers_gt_100k", "count": int(df["flag_mw_outlier"].sum()), "pct_of_loaded": round(100 * int(df["flag_mw_outlier"].sum()) / n_loaded, 2), "action": "Flagged (160k MW VA filings); safe under binary >=300 MW threshold"},
        {"issue_or_step": "negative_restoration_duration", "count": int(df["flag_neg_duration"].sum()), "pct_of_loaded": round(100 * int(df["flag_neg_duration"].sum()) / n_loaded, 2), "action": "Flagged (restoration excluded as post-event leaky anyway)"},
        {"issue_or_step": "nerc_region_imputed_from_state", "count": int(df["is_nerc_imputed"].sum()), "pct_of_loaded": round(100 * int(df["is_nerc_imputed"].sum()) / n_loaded, 2), "action": "Imputed missing 2024-2025 NERC Region from parsed US State"},
        {"issue_or_step": "final_cleaned_records", "count": n_final, "pct_of_loaded": round(100 * n_final / n_loaded, 2), "action": f"Major positive count = {int(df[target_cfg['target_col']].sum())} ({100 * df[target_cfg['target_col']].mean():.1f}%)"},
    ]
    save_csv(pd.DataFrame(summary_records), summary_dir / clean_cfg["cleaning_summary_file"], logger=logger)
    save_csv(df, summary_dir / clean_cfg["cleaned_dataset_file"], logger=logger)
    logger.info("Cleaned dataset saved: %d final records (%d major).", n_final, int(df[target_cfg["target_col"]].sum()))
    return df


if __name__ == "__main__":
    configuration = load_config()
    clean_and_validate_data(configuration)
