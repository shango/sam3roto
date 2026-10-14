"""Command-line client (M1): create a project and drive the engine without the UI.

sam3roto-cli new "D:/sh010/plate.####.exr" D:/sh010/sh010.s3r
sam3roto-cli segment D:/sh010/sh010.s3r --click 1001 812 433 --propagate both
sam3roto-cli segment D:/sh010/sh010.s3r --obj obj_0001 --click 1001 812 433 \\
    --obj obj_0002 --click 1001 300 200 --propagate both
sam3roto-cli export D:/sh010/sh010.s3r
"""

import argparse
import json
import sys
import threading
from pathlib import Path
from typing import Any

from sam3roto.core.project import PROJECT_EXT, PlateInfo, Project
from sam3roto.core.prompts import PromptLog
from sam3roto.export.shot import ExportSettings, export_shot
from sam3roto.io.exr import probe, read_rgb
from sam3roto.io.model_input import compute_gain, sample_frame_indices
from sam3roto.io.sequence import scan
from sam3roto.perf.schema import PRESETS, control, keys_for
from sam3roto.perf.store import effective, load_machine
from sam3roto.rpc.client import spawn_engine

MAX_VERIFIED_FRAMES = 500  # NFR-06, decision 0006 item 1


def create_project(
    pattern: str,
    folder: Path,
    rgb_source: str = "R,G,B",
    hold_missing: bool = False,
    long_edge: int = 2048,
) -> Project:
    """FR-PRJ-01/02: scan the plate, read metadata, compute the shot-wide gain."""
    seq = scan(pattern, allow_gaps=hold_missing)
    info = probe(seq.path(seq.first)).first
    x0, y0, x1, y1 = info.display_window
    plate = PlateInfo(
        pattern=pattern,
        first=seq.first,
        last=seq.last,
        width=x1 - x0 + 1,
        height=y1 - y0 + 1,
        pixel_aspect=info.pixel_aspect,
        data_window=list(info.data_window),
        display_window=list(info.display_window),
        rgb_source=rgb_source,
        hold_missing=hold_missing,
    )
    proj = Project(plate)
    proj.color.long_edge = long_edge
    frames = list(range(seq.first, seq.last + 1))
    samples = [
        read_rgb(seq.resolve(frames[i], hold_missing), rgb_source)
        for i in sample_frame_indices(len(frames))
    ]
    proj.color.gain = compute_gain(samples, proj.color.w, proj.color.ev)
    proj.save(folder)
    (folder / "prompts.jsonl").touch()
    return proj


def _engine_args(a: argparse.Namespace) -> list[str]:
    args = ["--adapter", a.adapter, "--settings", json.dumps(a.engine_settings)]
    if a.chunk_len is not None:
        args += ["--chunk-len", str(a.chunk_len)]
    if a.fake_gt:
        args += ["--fake-gt", str(a.fake_gt)]
    if a.fake_delay:
        args += ["--fake-delay", str(a.fake_delay)]
    return args


def parse_sets(items: list[str]) -> dict[str, Any]:
    """FR-PRF-11: `--set key=value` (key or PRF ID) to validated schema values."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"--set {item!r}: expected key=value")
        c = control(key.strip())
        if c.key == "long_edge":
            raise ValueError("long_edge is set when the project is created (new --long-edge)")
        out[c.key] = c.parse(text)
    return out


class _InOrder(argparse.Action):
    """Keeps `--obj`, `--click`, `--neg` and `--box` in command-line order (`prompts`), so
    each prompt goes to the `--obj` before it and one run can prompt several objects, then
    propagate them in the session the prompts were made in (decision 0010 item 2)."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        namespace.prompts = [*getattr(namespace, "prompts", []), (self.dest, values)]


Points = dict[int, list[tuple[float, float, int]]]


def prompt_groups(seq: list[tuple[str, Any]]) -> list[tuple[str | None, Points, Any]]:
    """`(obj, {frame: [(x, y, label)]}, box)` per `--obj`, in order; prompts before the
    first `--obj` go to a new object (obj None)."""
    groups: list[tuple[str | None, Points, Any]] = []
    for dest, v in seq:
        if dest == "obj":
            groups.append((v, {}, None))
            continue
        if not groups:
            groups.append((None, {}, None))
        obj, pts, _ = groups[-1]
        if dest == "box":
            groups[-1] = (obj, pts, v)
        else:
            pts.setdefault(int(v[0]), []).append((v[1], v[2], 1 if dest == "click" else 0))
    return groups


def segment(a: argparse.Namespace) -> int:
    folder: Path = a.project
    proj = Project.load(folder)
    try:
        eff = effective("roto", proj, load_machine(), job=parse_sets(a.set), job_preset=a.preset)
    except (ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    engine_keys = keys_for("roto", "engine", "gpu")
    a.engine_settings = {k: v for k, v in eff.items() if k in engine_keys}
    log = PromptLog(folder / "prompts.jsonl")
    done = threading.Event()
    state: dict[str, Any] = {"frames": 0}

    def on_notify(method: str, p: dict[str, Any]) -> None:
        if method == "mask_ready":
            state["frames"] += 1
        elif (
            method == "progress"
            and a.cancel_after
            and p["job"] != "build_frames"
            and p["done"] >= a.cancel_after
        ):
            if not state.get("cancel_sent"):
                state["cancel_sent"] = True
                threading.Thread(
                    target=lambda: eng.client.call("cancel", {"job": p["job"]})
                ).start()
        elif method == "job_done":
            state["job_done"] = p
            done.set()
        elif method == "objects_added":
            for o in p["objs"]:
                print(f"new object {o['id']} {o['name']}")

    eng = spawn_engine(on_notify, _engine_args(a))
    try:
        opened = eng.client.call("session.open", {"project": str(folder)})
        print(f"session: {opened['frame_count']} frames, model size {opened['model_size']}")
        for obj, clicks, box in prompt_groups(a.prompts):
            if (clicks or box) and obj is None:
                obj = proj.add_object().id
                proj.save(folder)
            for frame, pts in clicks.items():
                for x, y, label in pts:
                    kind = "pos_click" if label else "neg_click"
                    log.append(frame, obj, kind, {"x": x, "y": y})
                r = eng.client.call(
                    "prompt.points",
                    {
                        "frame": frame,
                        "obj": obj,
                        "points": [p[:2] for p in pts],
                        "labels": [p[2] for p in pts],
                    },
                )
                print(f"prompt {obj} @ {frame}: version {r['version']}")
            if box:
                frame, *xyxy = box
                log.append(int(frame), obj, "box", {"box": xyxy})
                r = eng.client.call("prompt.box", {"frame": int(frame), "obj": obj, "box": xyxy})
                print(f"box {obj} @ {int(frame)}: version {r['version']}")
        if a.concept:
            frame, text = a.concept
            r = eng.client.call("prompt.concept", {"frame": int(frame), "text": text})
            proj = Project.load(folder)
            for o in r["objs"]:
                new = proj.add_object(o["name"])
                assert new.id == o["id"], (new.id, o["id"])
                log.append(int(frame), o["id"], "concept", {"text": text})
            proj.save(folder)
        if a.propagate:
            start = a.start if a.start is not None else proj.plate.first
            r = eng.client.call("propagate", {"start": start, "direction": a.propagate})
            print(f"propagate job {r['job']}")
            done.wait()
            jd = state["job_done"]
            print(f"job {jd['status']}: {state['frames']} frames written")
            if jd["status"] == "failed":
                print(jd["error"], file=sys.stderr)
                return 1
        return 0
    finally:
        eng.stop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="sam3roto-cli",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="create a project from an EXR sequence")
    n.add_argument("pattern")
    n.add_argument("project", type=Path)
    n.add_argument("--rgb", default="R,G,B")
    n.add_argument("--hold-missing", action="store_true")
    n.add_argument("--long-edge", type=int, default=2048)
    s = sub.add_parser("segment", help="prompt and propagate through the engine")
    s.add_argument("project", type=Path)
    s.set_defaults(prompts=[])
    s.add_argument(
        "--obj",
        action=_InOrder,
        help="object the prompts after it go to (repeat for several objects); without it, "
        "prompts make a new object",
    )
    s.add_argument("--click", nargs=3, type=float, action=_InOrder, metavar=("F", "X", "Y"))
    s.add_argument("--neg", nargs=3, type=float, action=_InOrder, metavar=("F", "X", "Y"))
    s.add_argument(
        "--box", nargs=5, type=float, action=_InOrder, metavar=("F", "X0", "Y0", "X1", "Y1")
    )
    s.add_argument("--concept", nargs=2, metavar=("F", "TEXT"))
    s.add_argument("--propagate", choices=("fwd", "bwd", "both"))
    s.add_argument("--start", type=int)
    s.add_argument("--cancel-after", type=int, help="cancel after N frames (testing)")
    s.add_argument("--adapter", choices=("sam3", "fake"), default="sam3")
    s.add_argument("--chunk-len", type=int, help="development and tests: any window size")
    s.add_argument("--preset", choices=PRESETS, help="performance preset for this run")
    s.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="performance setting for this run, by key or PRF ID (docs/PERFORMANCE.md)",
    )
    s.add_argument("--fake-gt", type=Path)
    s.add_argument("--fake-delay", type=float, default=0.0)
    e = sub.add_parser(
        "export", help="write Cryptomatte and alpha EXRs, the .rbj and the Nuke .nk (PRD 10)"
    )
    e.add_argument("project", type=Path)
    e.add_argument("--out", type=Path, help="default <project>/exports")
    e.add_argument("--coverage", choices=("logits", "mask", "splines"), default="logits")
    e.add_argument("--first", type=int)
    e.add_argument("--last", type=int)
    e.add_argument("--no-crypto", action="store_true")
    e.add_argument("--no-alpha", action="store_true")
    e.add_argument("--no-rbj", action="store_true", help="skip the .rbj spline file")
    e.add_argument("--no-nk", action="store_true", help="skip the Nuke .nk Roto script")
    a = ap.parse_args(argv)
    if a.cmd == "new":
        if a.project.suffix != PROJECT_EXT:
            ap.error(f"project folder must end in {PROJECT_EXT}")
        p = create_project(a.pattern, a.project, a.rgb, a.hold_missing, a.long_edge)
        print(f"created {a.project}: {p.plate.first}-{p.plate.last}, gain {p.color.gain:.4f}")
        if (n := p.plate.last - p.plate.first + 1) > MAX_VERIFIED_FRAMES:
            print(
                f"warning: {n} frames; shots over {MAX_VERIFIED_FRAMES} frames are outside the "
                "verified range (NFR-06)",
                file=sys.stderr,
            )
        return 0
    if a.cmd == "export":
        st = ExportSettings(
            crypto=not a.no_crypto,
            alpha=not a.no_alpha,
            rbj=not a.no_rbj,
            nk=not a.no_nk,
            coverage=a.coverage,
            first=a.first,
            last=a.last,
            out_dir=a.out,
        )
        print(f"wrote {export_shot(a.project, st)}")
        return 0
    return segment(a)


if __name__ == "__main__":
    sys.exit(main())
