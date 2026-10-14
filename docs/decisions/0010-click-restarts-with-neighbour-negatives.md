# 0010: Click-object restarts use neighbouring objects as negative clicks

Date: 2026-10-14. Status: **accepted** (project owner, 2026-10-14, session 11); items 1 and 2 **built** and item 3 **measured** in session 12; the owner accepted the results on 2026-10-14 (merge, run A becomes the ELOT0138 reference). Extends decision 0007 item 3 (click group restarts). Evidence: decision 0008 item 9 (ELOT0138) and item 6 (pressure cooker), raw results in `plates/b4/` (not in git).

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

## As built (session 12, branch `m3-click-restarts`)

**Item 1.** `engine.seeding.neighbour_clicks` places one negative click at the most interior point of each neighbour's own pixels (outside the restarting mask) when the neighbour comes within `NEIGHBOUR_MARGIN` of it: 2% of the model frame's long edge, about 41 px on 2048 frames (provisional until the item 3 numbers). `correction_click(..., avoid=)` makes a correction negative when it lands inside any neighbour. The engine passes every other project object's stored mask on the restart frame (any group, locked objects and objects outside this propagation included) through a new `neighbours` argument of `SamAdapter.add_mask`; `Sam31Adapter` sends seed clicks plus neighbour negatives in one prompt, then corrects as before. Text objects still restart by re-running their text; their neighbours are kept for the case where no detection matches and the object falls back to clicks. Cost: two distance transforms per nearby neighbour, about 75 ms per restarting object with six neighbours at 2048x1152.

**Item 2.** Two parts:

- *Engine.* A propagation's first window used to be planned from the start frame alone, so it needed frames outside the session the prompts were made in (that session is centred on the prompt frame), and the engine reopened the session and restarted every object from its stored mask on the prompt frame itself. Now each leg (forward, backward) that starts inside the open session first runs the part of its window that lies inside it, both legs before either moves on, so SAM continues from its own memory in both directions; the next window starts `overlap` frames back from the session edge and restarts as before. With the CLI's `--chunk-len 100` on ELOT0138 (prompts on 1121, session 1071 to 1170) the window restarts move from 1211 (first changed frame 1212) and 1031 to 1161 and 1080. The UI gets the same behaviour, since it prompts in the engine it propagates with.
- *CLI.* `sam3roto-cli segment` takes several objects in one run: each `--click`, `--neg` and `--box` goes to the `--obj` before it (prompts before any `--obj` make a new object, as before), so a multi-object shot is prompted and propagated by one engine.

## Item 3, measured (session 12, A4500)

Three reruns from fresh copies of the projects (model frames only), all with `--start 1121 --chunk-len 100`, compared with the runs of sessions 9 and 7 (`plates/b4/rerun_0010.sh`, `plates/b4/compare_0010.py`, overlays `plates/b4/side_0010.py`; results in `plates/b4/s12_0010/` and the run folders' `compare_0010.json`):

- **A, items 1 and 2:** ELOT0138, all seven objects prompted with their final session 9 clicks and propagated in one process (`plates/ELOT0138_0010a.s3r`). Propagation 262 s (session 9: 277 s).
- **B, item 1 only:** same prompts, one process each, propagated in a separate process, so the windows match session 9 (`plates/ELOT0138_0010b.s3r`). 263 s.
- **M:** ELOT0191 b3mix (clicked person plus text "headrest") in one process as in B3 (`plates/ELOT0191_b3mix_0010.s3r`). 229 s (B3: 253 s).

Frame-to-frame IoU (frame against the one before), baseline / A / B:

| Object | 1121 | 1122 | 1212 | Notes |
| --- | --- | --- | --- | --- |
| Butcher block (obj_0005) | 0.52 / 0.96 / 0.96 | 0.51 / 0.96 / 0.96 | 0.58 / 0.99 / 0.99 | The baseline tracked about half the board (26k px against the prompt's 50k) on every frame but the prompt; A and B keep the whole board on all 240 frames (IoU 0.96 against the prompt throughout). Item 1 alone fixes it |
| Island (obj_0007) | 0.63 / 0.64 / 0.66 | 0.63 / 0.65 / 0.66 | 0.98 / 1.00 / 0.99 | Not a restart problem: the 1121 prompt mask lacks the left panel (131k px against about 205k on every propagated frame, 0008 item 9). Needs a better prompt. In A the island now goes around the block; in the baseline it took part of the block's top; in B it has specks along the countertop under the block |
| Pressure cooker (obj_0006) | 0.98 / 0.96 / 0.97 | 0.97 / 0.96 / 0.97 | 0.95 / 0.99 / 0.97 | The baseline lost about 5% of its area after the 1211 restart (a hole in the lid); A stays stable to 1240. In A its prompt mask on 1121 came out 2% different (IoU 0.98 against the one-object prompt), because the other objects were prompted in the same session first |

The other objects against the current run (decision criterion: IoU 0.995 or more):

| Run | Man | Woman | Fridge | Microwave |
| --- | --- | --- | --- | --- |
| B, mean IoU (worst frame) | 1.000 (1.000) | 1.000 (1.000) | 0.993 (0.990) | 1.000 (1.000) |
| A, mean IoU (worst frame) | 0.994 (0.983) | 0.998 (0.995) | 0.994 (0.987) | 0.998 (0.992) |

ELOT0191 b3mix (M against B3): person mean 0.998, worst 0.9955 (unchanged); the three text headrests mean 0.993 to 0.996, worst 0.954 late in the shot.

**Reading.** The criterion "other objects unchanged at 0.995" is not met to the letter, for two reasons that are not regressions: item 2 moves the window restarts (1211 and 1031 become 1161 and 1080), so every object is re-seeded on different frames, and the fridge's restarts now carry neighbour negatives. Their frame-to-frame stability is the same as before (lowest values within 0.001 to 0.005 of the baseline), and the overlays of the most changed frames (man 1175, fridge 1224) are equal or slightly cleaner. The two objects 0010 was written for are fixed: the block on every frame, the cooker's late change gone. The island's remaining jump comes from its prompt. Recommendation: make A the behaviour (merge), keep `NEIGHBOUR_MARGIN` at 2%, and rerun the real-shot spline gates on run A's masks as the new ELOT0138 reference. **Accepted by the owner (2026-10-14)** and done: `plates/ELOT0138.s3r` is now run A (session 9's run kept as `plates/ELOT0138_s9.s3r`); all five real-shot gates pass, with the pressure cooker on the whole shot again (fit IoU mean 0.990, min 0.983, slide p95 1.2 px) and the butcher block as a new gate (0.993, 0.970, 2.0 px), thresholds unchanged.

## Artist-facing impact

Objects that touch other objects (things on tables, props in hands, furniture against furniture) keep their identity across window boundaries instead of jumping to the neighbour or to the background. Nothing changes in the UI or in file formats. With item 2, a CLI run gives the same masks as the same prompts in the UI.

## What this unlocks

The pressure cooker's real-shot gate goes back to the full frame range (it covers 1001-1211 until then, `tests/unit/test_spline_real_shots.py`), and the island and butcher block can join the rigid real-shot gates.
