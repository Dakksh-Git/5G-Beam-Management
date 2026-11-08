"""Write v2 data cards (docs/v2/data_cards/<id>.{md,json}) and docs/v2/data_manifest.json.

Usage: python scripts/v2_data_cards.py [S9 S31 ...]   (default: every registered, available scenario)
Data root: env BEAMMGMT_DATA_ROOT (default <repo>/data/raw).
"""

import sys
from pathlib import Path

from beammgmt.v2.data.cards import write_cards
from beammgmt.v2.data.registry import REPO_ROOT, load_registry

ids = sys.argv[1:] or [s.id for s in load_registry().values() if s.available()]
cards = write_cards(ids, REPO_ROOT / "docs" / "v2" / "data_cards", REPO_ROOT / "docs" / "v2" / "data_manifest.json")
for sid, c in cards.items():
    print(sid, c["frames"], "frames", c["passes"], "passes", f"{c['measured_hz']:.2f} Hz", f"link {c['link_fraction']:.3f}",
          "tie", {k: round(v, 3) for k, v in c["near_tie_rate_link_frames"].items()})
