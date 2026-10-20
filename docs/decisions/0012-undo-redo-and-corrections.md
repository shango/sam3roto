# 0012: Undo and redo of prompts and propagations, and corrections on propagated frames

Date: 2026-10-20 (session 14). Status: **proposed**, needs the owner's sign-off before M2.4 is built. Touches PRD 7 (RPC table, `SamAdapter`), PRD 8 (which mask version is current), PRD 11 (undo model).

## Problem

**Undo needs the engine.** PRD 11 says undoing a prompt restores the mask from before it, and undoing a propagation deletes the mask versions it wrote. Only the engine may write `masks.sqlite` (PRD 4, 7), and PRD 7 has no request for it. Deleting rows is not enough on its own: SAM 3.1 also remembers every click it was sent and every frame it tracked. After an undo it must forget them, or the next click or propagation still follows the undone click.

**A correction on a propagated frame can reach SAM alone.** When the artist clicks on a frame whose mask came from a propagation, SAM normally refines it from its memory of the tracked frames. That memory is gone after the project is reopened (new engine), after an undo (as above), and whenever the adapter rebuilds its session for another object group (decision 0007). SAM then gets only the artist's click on that frame: a lone negative click gives a poor mask, because SAM does not know which object it subtracts from (HANDOFF, known gaps, found in B3). In the app this is the first correction after reopening a shot, which is the heart of M2's exit test (an artist cuts out one object with corrections).

## Proposal

1. **Three engine requests**, run on the inference worker like prompts (`E_BUSY` while a job runs):

   | Method | Params | Result |
   | --- | --- | --- |
   | `job.undo` | job id | frames and objects touched |
   | `job.redo` | job id | frames and objects touched |
   | `job.discard` | job ids, or all undone jobs | ack |

   `job.undo` marks the job undone; every read skips versions written by undone jobs, so the version before it is current again. `job.redo` makes them current again. Both send `mask_ready` for each frame touched, so the viewer and timeline update as they do today. `job.discard` deletes an undone job's versions for good. The UI discards a job once it can no longer be redone: a new step is made after an undo (Qt drops the undone steps), or the project is closed with undone steps on the stack. When a project is opened, any undone jobs left by a crash are discarded, so reopening shows what the artist last saw.

   *Why hide first and delete later:* redoing a 4 minute propagation is instant and gives back exactly the same masks, instead of a 4 minute rerun. `masks.sqlite`'s format does not change (the `jobs.status` value `undone` already exists). PRD 8's "undo deletes the versions" still holds, at the moment the redo is no longer possible.

   *Alternative B (simpler, not recommended):* undo deletes at once, as PRD 8 is written today; redo reruns the prompt (under a second) or the propagation (as long as the first run, nearly the same masks per NFR-09).

2. **SAM forgets.** After an undo or redo the engine drops the objects concerned from SAM's open session. For a propagation, SAM's memory of the frames it tracked is dropped too (the adapter rebuilds its click group on next use, about 0.03 s per prompted frame). The next prompt or propagation picks those objects up again from the project's own record (item 3), so SAM's memory always matches the prompt log. The prompt log stays append-only: undoing a click or box appends a `remove` line (PRD 8, as today); redoing it appends the same prompt again as a new line with a new `seq`. No new prompt kind, no format change.

3. **Picking an object up from the record, and starting corrections from the mask on screen.**
   - When the artist prompts an object that SAM's open session does not hold (after a reopen, an undo or redo, or a session rebuild), the engine first replays that object's active prompts inside the open session from `prompts.jsonl`, without writing masks, then applies the new prompt. SAM then has the same clicks it would have had if nothing had been interrupted.
   - The first click on a frame that already has a propagated mask (a correction, not a fresh start) starts from that mask: the engine passes it to the adapter, which places the same seed clicks a window restart uses (decisions 0007 and 0010: clicks at the most interior points, a negative click in each nearby neighbour, up to 4 correction clicks until SAM reproduces the mask at IoU 0.98), then adds the artist's clicks on top. The base mask is the frame's last propagated version before its first prompt, so a replay rebuilds the same thing. A box always starts fresh (it says where the object is). Window restarts during a propagation stay as decision 0010 built them.
   - **Recommended: always start a correction from the mask on screen**, even when SAM still has the frame in memory. The artist corrects what they see, and the result does not depend on whether the project was reopened or the session rebuilt. Measured on ELOT0191 in M2.6 on the GPU (a correction both ways); if SAM's own memory turns out clearly better on frames it tracked in the same session, the seeding is kept only for frames it does not hold.

4. **The undo stack lives in the UI**: one `QUndoStack` per open project, in memory only (closing the project clears it, as in Nuke and Silhouette), limit 100 steps. One step per click, box, propagation (a cancelled one too: the frames it finished are one step) and layer edit (rename, show, lock, reorder now; colour, delete, merge and split with M3), and per setting change. Undo and redo wait while a job runs; the status bar says to cancel it first (Esc). Concept prompts (M3) use the same requests: undo hides their masks and removes the objects they made, redo brings them back with the same ids.

## What changes

- **Artist:** Ctrl+Z and Ctrl+Shift+Z for every click, box, propagation and layer edit; redo is instant; the first correction on a propagated frame after reopening a shot behaves as it would have before closing.
- **PRD 7:** the three requests in the RPC table; `SamAdapter.add_points` takes an optional base (mask plus neighbour masks) used only for the first prompt on that frame.
- **PRD 8:** the current mask is the highest version not written by an undone job; undone versions are deleted when they can no longer be redone.
- **PRD 11:** undo model as above (redo appends the prompt again, stack per open project in memory, limit 100, waits for running jobs).
- **Tests (CPU, fake adapter):** undo and redo of a click, a box and a propagation give back the exact earlier versions; `job.discard` deletes them; reopen discards leftovers; a correction on a propagated frame after reopening sends the base seed clicks plus the artist's click; replay after undo leaves SAM holding exactly the active prompts. GPU test in M2.6 for item 3's measurement.

## What approval unlocks

M2.4 (tools, prompt markers, propagate, progress and cancel, undo, autosave and lock file).
