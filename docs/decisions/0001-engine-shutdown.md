# 0001: `engine.shutdown` RPC method

Date: 2026-10-12. Status: adopted (small addition to PRD 7).

**Problem.** Closing the client end of a `multiprocessing.connection` while the client's reader thread is blocked in `recv` does not reliably deliver EOF to the engine (observed on Linux; Windows pipe handles with a pending read behave similarly). The engine then never exits and the UI has to kill it after a timeout.

**Decision.** Add `engine.shutdown` (no params, result `{}`), answered on the main thread like `engine.status` and `cancel`. The engine cancels any running job, replies, closes its session and its end of the pipe, and exits. The client's reader then sees EOF.

**Impact.** No file format change. PRD 7 method table gains one row.
