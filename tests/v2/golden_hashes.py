"""Content hashes of every FrameTable array, used to prove existing scenarios load bit-identically.

Regenerate (only if the loader is changed on purpose): python tests/v2/golden_hashes.py S9 S31 ...
"""
import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

GOLDEN_PATH = Path(__file__).with_name("golden_existing_scenarios.json")


def table_hashes(table: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in dataclasses.fields(table):
        if f.name == "meta":
            continue
        a = np.asarray(getattr(table, f.name))
        h = hashlib.sha256()
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(np.ascontiguousarray(a).astype(str).tobytes() if a.dtype.kind in "US" else np.ascontiguousarray(a).tobytes())
        out[f.name] = h.hexdigest()
    return out


if __name__ == "__main__":
    from beammgmt.v2.data.table import load_scenario

    ids = sys.argv[1:]
    gold = json.loads(GOLDEN_PATH.read_text()) if GOLDEN_PATH.exists() else {}
    for sid in ids:
        t = load_scenario(sid, use_cache=False)
        m = t.meta[sid]
        gold[sid] = {"arrays": table_hashes(t), "meta": {k: m[k] for k in ("csv_sha256", "powers_sha256", "site", "site_assumed", "n_frames", "noise_floor", "median_dt_s")}}
        print(sid, len(t))
    GOLDEN_PATH.write_text(json.dumps(gold, indent=1, sort_keys=True))
