# 0010: Click-object restarts use neighbouring objects as negative clicks

Date: 2026-10-14. Status: **accepted** (project owner, 2026-10-14, session 11), **to be built after A10** on the GPU box. Extends decision 0007 item 3 (click group restarts). Evidence: decision 0008 item 9 (ELOT0138) and item 6 (pressure cooker), raw results in `plates/b4/` (not in git).

## Problem

A clicked object is restarted from its stored mask whenever SAM 3.1 has to pick it up again without its tracking memory: at every chunk window boundary (decision 0007 item 3) and when a propagation run starts in a new process (the CLI prompts in one process and propagates in another). The restart sends clicks at the most interior points of the stored mask, then up to 4 correction clicks until SAM's mask matches the stored one (IoU 0.98).

When an object touches or rests on another object, SAM can read the same clicks as a different object, and the correction clicks run out before the mask comes back. On ELOT0138 (locked-off kitchen):

- **Butcher block on the island:** frame-to-frame IoU drops to 0.51 at 1121 and 1122 (new process) and to 0.58 at the 1212 window restart, while the five other objects stay at 0.98 or more.
- **Island:** 0.63 at the same frames.
- **Pressure cooker:** from the 1212 restart its mask leaks into the shelf below; points on a static object move up to 24 px and the spline's worst-frame fit drops to 0.941 (gate 0.95).

## Decision

1. **Neighbours as negative clicks.** When a click object restarts, every other object's mask on the restart frame (from `masks.sqlite`, any group) is a source of negative clicks: one at the most interior point of each neighbouring object whose mask lies within a margin of the restarting object's mask, placed before the correction loop. Correction clicks then work as in 0007 (largest error, positive or negative, up to 4), and a correction that lands inside a neighbour's mask is always negative.
2. **The CLI propagates in the prompting process.** `sam3roto-cli segment` with `--propagate` keeps one engine and one upstream session for the prompts and the propagation, so the first propagated frame continues SAM's own memory instead of restarting from the stored mask. The UI works this way already by design (one engine per project).
3. **Measured before it becomes the default:** ELOT0138 rerun with all seven objects; frame-to-frame IoU at 1121, 1122 and 1212 for the block, the island and the cooker; the other objects unchanged (IoU 0.995 or more against the current run); time per restart. ELOT0191 (`ELOT0191_b3mix.s3r`) must not change. GPU tests for both items.

## Artist-facing impact

Objects that touch other objects (things on tables, props in hands, furniture against furniture) keep their identity across window boundaries instead of jumping to the neighbour or to the background. Nothing changes in the UI or in file formats. With item 2, a CLI run gives the same masks as the same prompts in the UI.

## What this unlocks

The pressure cooker's real-shot gate goes back to the full frame range (it covers 1001-1211 until then, `tests/unit/test_spline_real_shots.py`), and the island and butcher block can join the rigid real-shot gates.
