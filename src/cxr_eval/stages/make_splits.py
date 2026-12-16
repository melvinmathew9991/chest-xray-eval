"""Stage: metadata + NIH map + image hashes -> patient-level splits with cohort flags."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.data.cohorts import add_cohort_columns, evaluability
from cxr_eval.data.nih_mapping import MappingError, attach_mapping
from cxr_eval.data.split import (
    assert_no_patient_leakage,
    assign_splits,
    merge_duplicate_groups,
    split_summary,
)
from cxr_eval.stages.common import ensure_parent, write_json


def choose_group_key(frame: pd.DataFrame, params: dict, coverage: dict) -> str:
    wanted = params["split"]["group_key"]
    if wanted == "rsna_patient_id":
        return "rsna_patient_id"
    if coverage["images_without_nih_mapping"] == 0:
        return "nih_patient_id"
    if params["split"]["allow_fallback"]:
        return "rsna_patient_id"
    raise MappingError(
        f"{coverage['images_without_nih_mapping']} labelled images have no NIH mapping and "
        "allow_fallback is false"
    )


def run(params: dict, root: str | Path = ".") -> dict:
    meta = pd.read_parquet(resolve(params, "metadata", root))
    mapping = pd.read_parquet(resolve(params, "nih_map", root))
    hashes = pd.read_parquet(resolve(params, "image_stats", root), columns=["patientId", "pixel_md5"])
    frame, coverage = attach_mapping(meta, mapping)
    frame = frame.merge(hashes, on="patientId", how="left", validate="one_to_one")
    frame["rsna_patient_id"] = frame["patientId"]

    group_key = choose_group_key(frame, params, coverage)
    frame["patient_key"] = frame[group_key].astype(str)
    frame["group_id"] = merge_duplicate_groups(frame, "patient_key", "pixel_md5")
    merged_patients = int(frame.groupby("group_id")["patient_key"].nunique().gt(1).sum())

    frame["split"] = assign_splits(frame, "group_id", params["split"], params["seed"])
    assert_no_patient_leakage(frame, "group_id")
    assert_no_patient_leakage(frame, "patient_key")
    frame = add_cohort_columns(frame, params["cohorts"])

    frame.to_parquet(ensure_parent(resolve(params, "splits", root)), index=False)

    reports = resolve(params, "reports_dir", root)
    intended = frame[frame["in_intended_use"]]
    summary = {
        "group_key_used": group_key,
        "fallback_used": group_key != params["split"]["group_key"],
        "leakage_check": "passed",
        "groups_merged_for_duplicate_images": merged_patients,
        "mapping_coverage": coverage,
        "all_images": split_summary(frame, "group_id"),
        "intended_use_cohort": split_summary(intended, "group_id"),
        "excluded_from_intended_use": int((~frame["in_intended_use"]).sum()),
    }
    write_json(summary, reports / "split_summary.json")
    test_counts = evaluability(intended[intended["split"] == "test"], params["cohorts"])
    test_counts.to_csv(reports / "test_subgroup_counts.csv", index=False, lineterminator="\n")
    return summary


def main() -> None:
    args = cli_args(__doc__)
    summary = run(load_params(args.params), args.root)
    print(f"split by {summary['group_key_used']}; leakage check {summary['leakage_check']}")


if __name__ == "__main__":
    main()
