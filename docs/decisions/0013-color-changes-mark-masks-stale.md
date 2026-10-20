# 0013: How a Color tab change marks masks stale

Date: 2026-10-20 (session 15). Status: **proposed**, needs the project owner's answer before the Color tab is built (M2.5b).

## Problem

FR-COL-02 and PRD 6: changing EV, the knee or the exposure target, or recomputing the auto exposure, invalidates the model frames and marks existing masks stale (they stay visible, flagged in the timeline, until re-propagated). Three things in the current design make this more than a UI change:

- **Only the engine writes `masks.sqlite`** (PRD 4, 7), and PRD 7 has no request that marks masks stale. `MaskStore.mark_stale` exists but nothing calls it.
- **Nothing records which model input a mask was made from.** The transform hash names the model-frame cache folder, but neither the masks nor the jobs store it. So the engine cannot notice a change by itself when it opens a session.
- **The UI owns `project.json`**, where the colour settings live. Writing the new settings and flagging the masks happen in two processes, and the box can lose power between them.

## Proposal

1. **A new engine request `session.mark_stale`** (no params; result: how many masks were flagged), run on the inference worker like prompts (`E_BUSY` while a job runs). It sets `stale` on every current mask of the open session.
2. **Order in the UI, crash-safe in the harmless direction:** Apply in the Color tab (a) asks the engine to mark masks stale, then (b) saves `project.json` with the new settings, then (c) reopens the session, which builds the new model frames with progress (or reuses a cached folder) and makes SAM start fresh (it picks objects up from the prompt log, decision 0012). A crash after (a) leaves masks flagged with the old settings still in place: re-propagating clears the flags. No order leaves changed settings with unflagged masks.
3. **Gain:** an EV change scales the stored gain by 2^(new EV - old EV), which is exact (EV multiplies after the clamp, PRD 6) and reads no frames. A change of the exposure target w, or "Recompute exposure", samples the plate again as at project creation, off the UI thread. A knee change keeps the gain.
4. **Not an undo step.** A colour change rebuilds the model input for the whole shot; undoing it could not un-flag the masks (the flag does not say which input they came from). Apply asks first when masks exist ("312 masks will be marked stale"). The artist changes a value back by hand; the old cache folder is reused at once.
5. **The long-edge cap stays fixed after creation** (as today; the engine's `NOT_YET` message). Masks are stored at model-frame size, so changing it also needs every stored mask resampled where the engine seeds from them. Left for after v1 unless the owner wants it.

No file format change. PRD 7 gains one row; PRD 11's Color tab gets an Apply button.

## Alternative B (automatic, not recommended now)

The engine records in `masks.sqlite` (a new `meta` table) the transform hash its masks were made from, and marks masks stale itself whenever it opens a session with a different one. This catches every path (hand edits of `project.json`, a future CLI command), but it is a store format change (version, migration and fixture under the versioning rules), and older projects have to assume their masks match their current settings. It would also allow per-job hashes later, which would let an undo of a colour change un-flag masks.

## Questions for the owner

1. Proposal (one request, ordered writes, not undoable, long edge fixed) or alternative B?
2. Is a colour change being outside the undo stack acceptable (PRD 11 lists "settings" among undo steps; this reads them as the Object tab's settings)?
