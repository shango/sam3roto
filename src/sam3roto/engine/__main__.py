"""Engine process entry: `python -m sam3roto.engine --address ... --authkey ...`."""

import argparse
import logging
import sys
from pathlib import Path

from sam3roto.engine.adapter import SamAdapter
from sam3roto.engine.server import Engine, serve
from sam3roto.rpc.transport import Channel, listen


def make_adapter(a: argparse.Namespace) -> SamAdapter:
    if a.adapter == "fake":
        from sam3roto.engine.fake import FakeSamAdapter

        return FakeSamAdapter(a.fake_gt, a.fake_delay, a.fake_oom_over)
    from sam3roto.engine.sam3_adapter import Sam31Adapter

    return Sam31Adapter()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sam3roto.engine")
    ap.add_argument("--address", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--authkey", required=True)
    ap.add_argument("--adapter", choices=("sam3", "fake"), default="sam3")
    ap.add_argument("--chunk-len", type=int, default=200)
    ap.add_argument("--fake-gt", type=Path, help="gt.npz from tools/make_synthetic.py")
    ap.add_argument("--fake-delay", type=float, default=0.0, help="seconds per frame")
    ap.add_argument("--fake-oom-over", type=int, help="simulate OOM above this window size")
    a = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(message)s"
    )
    with listen(a.address, a.family, a.authkey) as listener:
        channel = Channel(listener.accept())
    engine = Engine(make_adapter(a), channel.send, a.chunk_len)
    serve(channel, engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
