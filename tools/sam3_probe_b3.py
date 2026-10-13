# pyright: reportMissingImports=false
"""B3 probes: SAM 3.1 behaviour the real adapter depends on (BUILD_PLAN B3).

Windows GPU box only. Reuses the B2 spike harness (`tools/sam3_spike.py`):

    uv run python tools/sam3_probe_b3.py plates/ELOT0191.s3r --out plates/probe_b3 --skip-sha
    uv run python tools/sam3_probe_b3.py ... --steps boxpts,textclick,restart,stale,detbatch

Steps:
- boxpts: a box sent to the tracker as two corner points (labels 2 and 3, as in SAM 2)
  instead of a detector box prompt, which is a visual exemplar and resets the session.
- textclick: concept prompt then clicks with no propagation in between; upstream picks a
  tracker-only pass from its action history, so check which objects come back, and what
  changes when the history is cleared to force a full pass.
- restart: three ways to restart a concept window (decision 0006 item 3) against an
  unbroken text run: clicks only, concept with detections relabelled, concept plus
  clicks with a forced full pass.
- seedbox: tracker-only restarts seeded by clicks, with and without the mask box.
- stale: a click on a frame outside an earlier full pass (`tracking_bounds`).
- detbatch: are text masks identical across detector frame batches 1, 2, 4 (PRF-R16)?

Writes `results.json` after every step and overlays to `--out`.
"""

import argparse
import json
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from sam3_spike import Spike, build_frames, interior_points, iou, mask_of, save_overlay

from sam3roto.engine.seeding import correction_click, seed_points
from sam3roto.io import model_frames

HEADREST_TEXT = "headrest"


def ids_of(o: dict[str, Any]) -> list[int]:
    return [int(x) for x in o["out_obj_ids"]]


def masks_by_id(o: dict[str, Any]) -> dict[int, np.ndarray]:
    pairs = zip(o["out_obj_ids"], o["out_binary_masks"], strict=True)
    return {int(i): np.asarray(m, bool) for i, m in pairs}


def bbox(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


class Probe(Spike):
    def max_obj_id(self, sid: str) -> int:
        state = self.predictor._all_inference_states[sid]["state"]
        return int(state.get("tracker_metadata", {}).get("max_obj_id", -1))

    def clear_history(self, sid: str) -> None:
        self.predictor._all_inference_states[sid]["state"]["action_history"].clear()

    def click(self, sid: str, frame: int, obj_id: int, pts: list[list[float]], labels=None):
        return self.req(
            type="add_prompt",
            session_id=sid,
            frame_index=frame,
            points=self.rel(pts),
            point_labels=labels or [1] * len(pts),
            obj_id=obj_id,
        )["outputs"]

    def track(
        self, sid: str, start: int, count: int, direction: str = "forward"
    ) -> tuple[dict[int, dict[int, np.ndarray]], dict[str, Any]]:
        """Propagate; returns {frame: {obj_id: mask}} and the timing record."""
        out: dict[int, dict[int, np.ndarray]] = {}

        def keep(i: int, o: dict[str, Any]) -> None:
            out[i] = masks_by_id(o)

        stats = self.propagate(sid, start, count, keep, direction)
        stats.pop("allocated_trace_gb", None)
        return out, stats

    # Steps ----------------------------------------------------------------

    def boxpts(self) -> None:
        r = self.results["boxpts"] = {}
        pr = self.prompts["objects"]
        # References: click masks on frame 0 for the person and the left headrest.
        sid = self.new_session()
        ref = {
            "person": mask_of(self.click(sid, 0, 1, pr["person"]), 1, self.shape),
            "headrest_left": mask_of(self.click(sid, 0, 2, pr["headrest_left"]), 2, self.shape),
        }
        self.close(sid)
        h, w = self.shape
        boxes = {"person": [float(v) for v in self.prompts["box"]], "headrest_left": None}
        boxes["headrest_left"] = bbox(ref["headrest_left"])
        for name, (x0, y0, x1, y1) in boxes.items():
            rr: dict[str, Any] = {"box": [x0, y0, x1, y1]}
            r[name] = rr
            # Tracker box: corner points, labels 2 (top left) and 3 (bottom right).
            sid = self.new_session()
            res, t = self.timed_prompt(
                session_id=sid,
                frame_index=0,
                points=self.rel([[x0, y0], [x1, y1]]),
                point_labels=[2, 3],
                obj_id=1,
            )
            m = mask_of(res["outputs"], 1, self.shape)
            rr["corner_latency_s"] = round(t, 3)
            rr["corner_iou_vs_click"] = round(iou(m, ref[name]), 4)
            rr["corner_ids"] = ids_of(res["outputs"])
            save_overlay(self.out / f"boxpts_{name}_f0000.jpg", self.frame(0), [m, ref[name]])
            # Box plus one negative click outside the object but inside the box.
            if name == "person":
                neg = [x0 + 20, y0 + 20]
                o2 = self.click(sid, 0, 1, [[x0, y0], [x1, y1], neg], [2, 3, 0])
                rr["corner_plus_neg_ids"] = ids_of(o2)
                rr["corner_plus_neg_area_ratio"] = round(
                    float(mask_of(o2, 1, self.shape).sum() / max(m.sum(), 1)), 4
                )
            frames, stats = self.track(sid, 0, 59)
            rr["corner_track"] = {
                "frames": len(frames),
                "empty": sum(1 for f in frames.values() if 1 not in f or not f[1].any()),
                "fps_steady": stats["fps_steady"],
            }
            self.close(sid)
            # Detector box: a visual exemplar prompt.
            sid = self.new_session()
            xywh = [x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h]
            res, t = self.timed_prompt(
                session_id=sid, frame_index=0, bounding_boxes=[xywh], bounding_box_labels=[1]
            )
            o = res["outputs"]
            rr["detector_latency_s"] = round(t, 3)
            rr["detector_ids"] = ids_of(o)
            rr["detector_ious_vs_click"] = [
                round(iou(np.asarray(mm, bool), ref[name]), 4) for mm in o["out_binary_masks"]
            ]
            self.close(sid)
            print("boxpts", name, json.dumps(rr))

    def textclick(self) -> None:
        """Concept, then a click, with no propagation in between."""
        r = self.results["textclick"] = {}
        n = 60
        speaker = self.prompts["objects"]["door_speaker"]
        for variant in ("direct", "cleared"):
            sid = self.new_session()
            o = self.req(type="add_prompt", session_id=sid, frame_index=0, text=HEADREST_TEXT)
            det_ids = ids_of(o["outputs"])
            click_id = self.max_obj_id(sid) + 1
            self.click(sid, 0, click_id, speaker)
            if variant == "cleared":
                self.clear_history(sid)
            frames, stats = self.track(sid, 0, n - 1)
            present = {
                i: sum(1 for f in frames.values() if i in f and f[i].any())
                for i in [*det_ids, click_id]
            }
            r[variant] = {
                "detector_ids": det_ids,
                "click_id": click_id,
                "frames": len(frames),
                "frames_with_object": present,
                "ids_last_frame": sorted(frames[max(frames)]) if frames else [],
                "fps_steady": stats["fps_steady"],
                "max_allocated_gb": stats["max_allocated_gb"],
            }
            last = frames.get(n - 1, {})
            save_overlay(
                self.out / f"textclick_{variant}_f{n - 1:04d}.jpg",
                self.frame(n - 1),
                list(last.values()),
            )
            self.close(sid)
            print("textclick", variant, json.dumps(r[variant]))

    def restart(self) -> None:
        """Restart a concept window at frame `lo` three ways; compare with an unbroken run."""
        r = self.results["restart"] = {}
        lo, hi = self.args.restart_window
        hi = min(hi, self.mf.count - 1)
        # Reference: unbroken text run 0..hi.
        sid = self.new_session()
        o = self.req(type="add_prompt", session_id=sid, frame_index=0, text=HEADREST_TEXT)
        ref_ids = ids_of(o["outputs"])
        ref, stats = self.track(sid, 0, hi)
        self.close(sid)
        r["reference"] = {"ids": ref_ids, "frames": len(ref), "fps_steady": stats["fps_steady"]}
        carried = {i: ref[lo][i] for i in ref_ids if i in ref[lo] and ref[lo][i].any()}
        r["carried"] = sorted(carried)
        folder = model_frames.window(self.mf, self.mf.first + lo, self.mf.first + hi)
        n = hi - lo + 1
        self.torch.cuda.empty_cache()

        def score(frames: dict[int, dict[int, np.ndarray]], idmap: dict[int, int]) -> dict:
            per: dict[str, Any] = {}
            for ref_id, new_id in idmap.items():
                vals = [
                    iou(
                        frames.get(i, {}).get(new_id, np.zeros(self.shape, bool)),
                        ref[lo + i][ref_id],
                    )
                    for i in range(n)
                    if ref_id in ref[lo + i]
                ]
                a = np.array(vals)
                per[str(ref_id)] = {
                    "mean": round(float(a.mean()), 4),
                    "min": round(float(a.min()), 4),
                    "end": round(float(a[-1]), 4),
                }
            return per

        def run(label: str, setup: Callable[[str], dict[int, int]]) -> None:
            sid = self.new_session(folder)
            try:
                idmap = setup(sid)
                frames, st = self.track(sid, 0, n - 1)
                extra = sorted({i for f in frames.values() for i in f} - set(idmap.values()))
                r[label] = {
                    "idmap": {str(k): v for k, v in idmap.items()},
                    "iou": score(frames, idmap),
                    "extra_ids": extra,
                    "fps_steady": st["fps_steady"],
                    "max_allocated_gb": st["max_allocated_gb"],
                }
                last = frames.get(n - 1, {})
                save_overlay(
                    self.out / f"restart_{label}_f{hi:04d}.jpg",
                    self.frame(hi),
                    [last.get(v, np.zeros(self.shape, bool)) for v in idmap.values()],
                )
            except Exception as e:
                r[label] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()}
            finally:
                self.close(sid)
                self.torch.cuda.empty_cache()
            print("restart", label, json.dumps({k: v for k, v in r[label].items() if k != "tb"}))

        def clicks_only(sid: str) -> dict[int, int]:
            idmap = {}
            for k, (ref_id, m) in enumerate(sorted(carried.items()), start=1):
                self.click(sid, 0, k, interior_points(m, 3))
                idmap[ref_id] = k
            return idmap

        def detect(sid: str) -> tuple[dict[int, np.ndarray], dict[int, int]]:
            o = self.req(type="add_prompt", session_id=sid, frame_index=0, text=HEADREST_TEXT)
            dets = masks_by_id(o["outputs"])
            match = {}
            for ref_id, m in carried.items():
                best = max(dets, key=lambda d: iou(dets[d], m), default=None)
                if best is not None and iou(dets[best], m) >= 0.5 and best not in match.values():
                    match[ref_id] = best
            return dets, match

        def relabel(sid: str) -> dict[int, int]:
            _, match = detect(sid)
            return match

        def concept_clicks(sid: str) -> dict[int, int]:
            _, match = detect(sid)
            for d in match.values():
                self.req(type="remove_object", session_id=sid, obj_id=d, is_user_action=False)
            idmap = {}
            nxt = self.max_obj_id(sid) + 1
            for ref_id, m in sorted(carried.items()):
                self.click(sid, 0, nxt, interior_points(m, 3))
                idmap[ref_id] = nxt
                nxt += 1
            self.clear_history(sid)
            return idmap

        run("clicks_only", clicks_only)
        run("relabel", relabel)
        run("concept_clicks", concept_clicks)

    def seedbox(self) -> None:
        """Tracker-only window restarts seeded with `seed_points` clicks, with and without the
        mask's bounding box as corner points, for concept headrests and a clicked person."""
        r = self.results["seedbox"] = {}
        lo, hi = self.args.restart_window
        hi = min(hi, self.mf.count - 1)
        n = hi - lo + 1
        refs: dict[str, dict[int, dict[int, np.ndarray]]] = {}
        sid = self.new_session()
        self.req(type="add_prompt", session_id=sid, frame_index=0, text=HEADREST_TEXT)
        refs["headrest"], _ = self.track(sid, 0, hi)
        self.close(sid)
        sid = self.new_session()
        self.click(sid, 0, 1, self.prompts["objects"]["person"])
        refs["person"], _ = self.track(sid, 0, hi)
        self.close(sid)
        self.torch.cuda.empty_cache()
        folder = model_frames.window(self.mf, self.mf.first + lo, self.mf.first + hi)
        for ref_name, ref in refs.items():
            carried = {i: m for i, m in ref[lo].items() if m.any()}
            for variant in self.args.seed_variants.split(","):
                label = f"{ref_name}_{variant}"
                sid = self.new_session(folder)
                try:
                    idmap = {}
                    for k, (ref_id, m) in enumerate(sorted(carried.items()), start=1):
                        pts = [list(p) for p in seed_points(m)]
                        labels = [1] * len(pts)
                        if variant.startswith("box_"):
                            x0, y0, x1, y1 = bbox(m)
                            pts = [[x0, y0], [x1, y1], *pts]
                            labels = [2, 3, *labels]
                        got = mask_of(self.click(sid, 0, k, pts, labels), k, self.shape)
                        rounds = 0
                        while variant.endswith("_fix") and rounds < 4:
                            fix = correction_click(m, got)
                            if fix is None or iou(got, m) >= 0.98:
                                break
                            pts.append(list(fix[0]))
                            labels.append(fix[1])
                            got = mask_of(self.click(sid, 0, k, pts, labels), k, self.shape)
                            rounds += 1
                        r.setdefault(f"{ref_name}_{variant}_rounds", {})[str(ref_id)] = rounds
                        idmap[ref_id] = k
                    frames, st = self.track(sid, 0, n - 1)
                    per = {}
                    for ref_id, k in idmap.items():
                        a = np.array(
                            [
                                iou(
                                    frames.get(i, {}).get(k, np.zeros(self.shape, bool)),
                                    ref[lo + i][ref_id],
                                )
                                for i in range(n)
                                if ref_id in ref[lo + i]
                            ]
                        )
                        per[str(ref_id)] = {
                            "seed": round(float(a[0]), 4),
                            "mean": round(float(a.mean()), 4),
                            "min": round(float(a.min()), 4),
                            "end": round(float(a[-1]), 4),
                        }
                    r[label] = {"iou": per, "fps_steady": st["fps_steady"]}
                    last = frames.get(n - 1, {})
                    save_overlay(
                        self.out / f"seedbox_{label}_f{hi:04d}.jpg",
                        self.frame(hi),
                        [last.get(k, np.zeros(self.shape, bool)) for k in idmap.values()],
                    )
                except Exception as e:
                    r[label] = {"error": f"{type(e).__name__}: {e}"}
                finally:
                    self.close(sid)
                    self.torch.cuda.empty_cache()
                print("seedbox", label, json.dumps(r[label]))

    def stale(self) -> None:
        """Full text pass over 0..99, then a click on frame 150 and a pass from there."""
        r = self.results["stale"] = {}
        sid = self.new_session()
        self.req(type="add_prompt", session_id=sid, frame_index=0, text=HEADREST_TEXT)
        self.track(sid, 0, 99)
        f = min(150, self.mf.count - 41)
        click_id = self.max_obj_id(sid) + 1
        try:
            o = self.click(sid, f, click_id, self.prompts["objects"]["door_speaker"])
            r["click_ids"] = ids_of(o)
            r["click_area"] = int(mask_of(o, click_id, self.shape).sum())
            frames, _st = self.track(sid, f, 39)
            r["frames"] = [*sorted(frames)[:3], "...", *sorted(frames)[-3:]] if frames else []
            r["frame_count"] = len(frames)
            r["click_obj_nonempty"] = sum(
                1 for m in frames.values() if click_id in m and m[click_id].any()
            )
            r["ids_seen"] = sorted({i for m in frames.values() for i in m})
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"
            r["tb"] = traceback.format_exc()
        self.close(sid)
        print("stale", json.dumps({k: v for k, v in r.items() if k != "tb"}))

    def detbatch_masks(self) -> None:
        r = self.results["detbatch_masks"] = {}
        model = self.predictor.model
        default = model.batched_grounding_batch_size
        n = 40
        runs: dict[int, dict[int, dict[int, np.ndarray]]] = {}
        try:
            for b in (4, 2, 1):
                model.batched_grounding_batch_size = b
                sid = self.new_session()
                self.req(type="add_prompt", session_id=sid, frame_index=0, text=HEADREST_TEXT)
                runs[b], _ = self.track(sid, 0, n - 1)
                self.close(sid)
                self.torch.cuda.empty_cache()
        finally:
            model.batched_grounding_batch_size = default
        base = runs[4]
        for b in (2, 1):
            vals = []
            ids_equal = True
            for i, objs in base.items():
                other = runs[b].get(i, {})
                ids_equal &= sorted(objs) == sorted(other)
                for k, m in objs.items():
                    vals.append(iou(m, other.get(k, np.zeros_like(m))))
            r[f"4_vs_{b}"] = {
                "ids_equal": ids_equal,
                "min_iou": round(min(vals), 6) if vals else None,
                "identical": all(v == 1.0 for v in vals),
            }
        print("detbatch_masks", json.dumps(r))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("--out", type=Path, default=Path("probe_b3"))
    ap.add_argument("--prompts", help="JSON file with the sam3_spike DEFAULT_PROMPTS keys")
    ap.add_argument("--skip-sha", action="store_true")
    ap.add_argument("--vram-reserve-gb", type=float, default=1.5)
    ap.add_argument("--det-batch", type=int, default=4)
    ap.add_argument("--restart-window", type=int, nargs=2, default=(100, 199))
    ap.add_argument("--seed-variants", default="clicks,box_clicks,clicks_fix")
    ap.add_argument("--steps", default="boxpts,textclick,restart,stale,detbatch")
    args = ap.parse_args()
    args.compile = False
    args.out.mkdir(parents=True, exist_ok=True)
    mf = build_frames(args.project)
    p = Probe(args, mf)
    path = args.out / "results.json"

    def save() -> None:
        p.results["peak_overall"] = p.mem()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(p.results, indent=2), encoding="utf-8")
        tmp.replace(path)

    p.load()
    save()
    plan: list[tuple[str, Callable[[], None]]] = [
        ("boxpts", p.boxpts),
        ("textclick", p.textclick),
        ("restart", p.restart),
        ("seedbox", p.seedbox),
        ("stale", p.stale),
        ("detbatch", p.detbatch_masks),
    ]
    steps = set(args.steps.split(","))
    for name, step in plan:
        if name not in steps:
            continue
        t0 = time.perf_counter()
        try:
            step()
        except Exception as e:
            p.results.setdefault("errors", {})[name] = f"{type(e).__name__}: {e}"
            print(f"step {name} failed:\n{traceback.format_exc()}")
            for sid in list(p.predictor._all_inference_states):
                p.close(sid)
        p.results.setdefault("step_s", {})[name] = round(time.perf_counter() - t0, 1)
        p.torch.cuda.empty_cache()
        save()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
