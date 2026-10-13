"""Check stored masks after a propagation: frame coverage, empty frames, logits present and
agreeing with the masks, frame-to-frame IoU (lowest frames, and around given frames such as
window restarts). Used for the B3 CLI runs on ELOT0191.

    uv run python tools/check_masks.py plates/ELOT0191_b3.s3r obj_0001 --around 1211,1031
"""

import argparse
import itertools
from pathlib import Path

import numpy as np

from sam3roto.engine.seeding import mask_iou
from sam3roto.store import logits as lg
from sam3roto.store.masks import MaskStore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("objs", help="comma-separated object ids")
    ap.add_argument("--around", default="", help="comma-separated frames to show IoU around")
    a = ap.parse_args()
    store = MaskStore(a.project / "masks.sqlite")
    try:
        blobs = store.db.execute("SELECT logits FROM masks WHERE logits IS NOT NULL")
        sizes = [len(b) / 1024 for (b,) in blobs]
        rows = store.db.execute("SELECT COUNT(*) FROM masks").fetchone()[0]
        if sizes:
            print(
                f"rows {rows}, with logits {len(sizes)}, logits KB mean {np.mean(sizes):.1f}"
                f" min {min(sizes):.1f} max {max(sizes):.1f}"
            )
        for obj in a.objs.split(","):
            frames = store.frames(obj)
            recs = {f: store.get(obj, f, logits=True) for f in frames}
            got = {f: r for f, r in recs.items() if r is not None}
            empty = sum(1 for r in got.values() if not r.mask.any())
            with_logits = [r for r in got.values() if r.logits is not None]
            agree = [mask_iou(lg.to_mask(r.logits, *r.mask.shape), r.mask) for r in with_logits]  # type: ignore[arg-type]
            step = {
                b: mask_iou(got[a].mask, got[b].mask)
                for a, b in itertools.pairwise(frames)
                if a in got and b in got
            }
            worst = sorted(step.items(), key=lambda kv: kv[1])[:4]
            print(
                f"{obj}: frames {frames[0]}-{frames[-1]} ({len(frames)}), empty {empty},"
                f" without logits {len(got) - len(with_logits)},"
                f" logits vs mask IoU min {min(agree, default=float('nan')):.4f}"
            )
            print(
                f"  frame-to-frame IoU median {np.median(list(step.values())):.4f}, lowest"
                f" {', '.join(f'{f}: {v:.4f}' for f, v in worst)}"
            )
            for f in (int(x) for x in a.around.split(",") if x):
                if f - 1 in got and f in got and f + 1 in got:
                    print(f"  around {f}: {step[f]:.4f} {step[f + 1]:.4f}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
