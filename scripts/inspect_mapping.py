"""Print the structure of the RSNA->NIH mapping JSON so its fields can be checked by eye.

Usage: python scripts/inspect_mapping.py data/raw/nih/pneumonia-challenge-dataset-mappings_2018.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter


def main(path: str) -> None:
    with open(path, encoding="utf-8") as fh:
        obj = json.load(fh)
    print("top-level type:", type(obj).__name__)
    records = obj if isinstance(obj, list) else next(
        (v for v in obj.values() if isinstance(v, list)), list(obj.values()))
    print("records:", len(records))
    keys = Counter(k for r in records if isinstance(r, dict) for k in r)
    print("keys (count):", dict(keys))
    for record in records[:3]:
        print(json.dumps(record)[:500])


if __name__ == "__main__":
    main(sys.argv[1])
