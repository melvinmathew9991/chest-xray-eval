"""Check that params.yaml eval.criteria still equals the locked ACCEPTANCE_CRITERIA.md v1.0."""

from __future__ import annotations

import re
from pathlib import Path

# (params key, regex that extracts the locked value from the document)
LOCKED_PATTERNS = {
    "sensitivity_min": r"\*\*AC-1\*\*.*?Point estimate \*\*≥ ([0-9.]+)\*\*",
    "sensitivity_ci_lower_min": r"\*\*AC-1\*\*.*?lower 95% CI bound \*\*≥ ([0-9.]+)\*\*",
    "specificity_min": r"\*\*AC-2\*\*.*?Point estimate \*\*≥ ([0-9.]+)\*\*",
    "auroc_min": r"\*\*AC-3\*\*.*?Point estimate \*\*≥ ([0-9.]+)\*\*",
    "subgroup_max_gap": r"\*\*AC-4\*\*.*?overall sensitivity − ([0-9.]+)\*\*",
    "ece_max": r"\*\*AC-6\*\*.*?\*\*≤ ([0-9.]+)\*\*",
    "robust_sensitivity_drop_max": r"\*\*AC-7\*\*.*?sensitivity drop \*\*≤ ([0-9.]+)\*\*",
    "robust_auroc_drop_max": r"\*\*AC-7\*\*.*?AUROC drop \*\*≤ ([0-9.]+)\*\*",
    "pointing_game_min": r"\*\*AC-9\*\*.*?\*\*≥ ([0-9]+)%\*\*",
}
TARGET_SPEC = r"\*\*Target specificity: ([0-9.]+)\.\*\*"


def check_locked(params: dict, doc_path: Path) -> list[str]:
    text = doc_path.read_text(encoding="utf-8")
    problems = []
    crit = params["eval"]["criteria"]
    for key, pattern in LOCKED_PATTERNS.items():
        match = re.search(pattern, text, flags=re.S)
        if not match:
            problems.append(f"could not find locked value for {key} in {doc_path.name}")
            continue
        locked = float(match.group(1)) / (100 if key == "pointing_game_min" else 1)
        if abs(locked - float(crit[key])) > 1e-9:
            problems.append(f"{key}: params {crit[key]} != locked {locked}")
    spec = re.search(TARGET_SPEC, text)
    if not spec or abs(float(spec.group(1)) - params["eval"]["target_specificity"]) > 1e-9:
        problems.append("eval.target_specificity differs from the locked target specificity")
    return problems
