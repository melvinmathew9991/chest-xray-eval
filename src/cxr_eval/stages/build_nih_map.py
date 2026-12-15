"""Stage: RSNA->NIH mapping JSON -> data/interim/nih_map.parquet (+ validation report)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cxr_eval.config import cli_args, load_params, resolve
from cxr_eval.data.nih_mapping import MappingError, check_against_data_entry, load_mapping
from cxr_eval.stages.common import ensure_parent, write_json

EMPTY = pd.DataFrame({"patientId": pd.Series(dtype=str), "nih_image": pd.Series(dtype=str),
                      "nih_patient_id": pd.Series(dtype="int64")})


def run(params: dict, root: str | Path = ".") -> dict:
    out_path = ensure_parent(resolve(params, "nih_map", root))
    report_path = resolve(params, "reports_dir", root) / "nih_mapping_check.json"
    try:
        mapping = load_mapping(resolve(params, "mapping_json", root))
        report = {"status": "ok", "mapping_rows": len(mapping),
                  "unique_nih_patients": int(mapping["nih_patient_id"].nunique())}
        report.update(check_against_data_entry(mapping, resolve(params, "nih_data_entry", root)))
    except MappingError as err:
        if not params["split"]["allow_fallback"]:
            write_json({"status": "failed", "error": str(err)}, report_path)
            raise
        mapping = EMPTY
        report = {"status": "unavailable_fallback", "error": str(err)}
    mapping.to_parquet(out_path, index=False)
    write_json(report, report_path)
    return report


def main() -> None:
    args = cli_args(__doc__)
    print(run(load_params(args.params), args.root))


if __name__ == "__main__":
    main()
