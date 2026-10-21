"""Engine process entry: `python -m sam3roto.engine --address ... --authkey ...`."""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from sam3roto.engine.adapter import SamAdapter
from sam3roto.engine.server import Engine, serve
from sam3roto.rpc.transport import Channel, listen


def make_adapter(a: argparse.Namespace, settings: dict[str, Any] | None = None) -> SamAdapter:
    if a.adapter == "fake":
        from sam3roto.engine.fake import FakeSamAdapter

        return FakeSamAdapter(
            a.fake_gt, a.fake_delay, a.fake_oom_over, a.fake_load_s, a.fake_load_error
        )
    from sam3roto.engine.sam3_adapter import Sam31Adapter, Sam31Settings

    return Sam31Adapter(Sam31Settings.from_perf(settings or {}))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sam3roto.engine")
    ap.add_argument("--address")
    ap.add_argument("--family")
    ap.add_argument("--authkey")
    ap.add_argument(
        "--preflight", action="store_true", help="print a CUDA report as JSON and exit (FR-APP-01)"
    )
    ap.add_argument("--adapter", choices=("sam3", "fake"), default="sam3")
    ap.add_argument(
        "--chunk-len", type=int, help="development and tests: any window size, over --settings"
    )
    ap.add_argument("--settings", default="{}", help="sam3roto.perf settings as JSON")
    ap.add_argument("--fake-gt", type=Path, help="gt.npz from tools/make_synthetic.py")
    ap.add_argument("--fake-delay", type=float, default=0.0, help="seconds per frame")
    ap.add_argument("--fake-oom-over", type=int, help="simulate OOM above this window size")
    ap.add_argument("--fake-load-s", type=float, default=0.0, help="model load time, s")
    ap.add_argument("--fake-load-error", help="the model never loads, with this error")
    ap.add_argument(
        "--frame-pass",
        choices=("process", "thread"),
        help="where the plate cache pass runs (default: process for sam3, thread for fake)",
    )
    ap.add_argument(
        "--frame-pass-delay", type=float, default=0.0, help="tests: seconds per plate frame"
    )
    a = ap.parse_args(argv)
    if a.preflight:
        from sam3roto.engine.preflight import report

        print(json.dumps(report(a.adapter)), flush=True)
        return 0
    if not (a.address and a.family and a.authkey):
        ap.error("--address, --family and --authkey are required")
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(message)s"
    )
    with listen(a.address, a.family, a.authkey) as listener:
        channel = Channel(listener.accept())
    settings = json.loads(a.settings)
    frame_pass = a.frame_pass or ("thread" if a.adapter == "fake" else "process")
    engine = Engine(
        make_adapter(a, settings),
        channel.send,
        settings=settings,
        frame_pass=frame_pass,
        frame_delay=a.frame_pass_delay,
        own_output=True,
    )
    if a.chunk_len is not None:  # outside PRF-R02's range for short synthetic shots
        engine.chunk_len = engine.settings["chunk_len"] = a.chunk_len
    serve(channel, engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
