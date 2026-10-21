# sam3 API notes (M0)

Exact upstream calls behind `SamAdapter` (PRD 7). Every sam3 call in `sam3roto.engine` must match this file; update it whenever the pin moves.

## Pin

| Item | Value |
| --- | --- |
| Repo | `https://github.com/facebookresearch/sam3` |
| Commit | `0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc` (2026-10-06, "Add SAM3 instance cap, seed frame and reverse box pass") |
| SAM 3.1 landed | `9f22cb9` (2026-03-27, "SAM 3.1 Release (#503)") |
| Why this commit | Includes `74882c2` (caller-mask conditioning, `force_tracker_propagation`) and `2530a8a` (GPU memory leak on `close_session`). Both matter for chunked propagation |
| License | SAM License (LICENSE file, updated 2025-11-19). The package classifier says MIT; the LICENSE file governs |
| Checkpoint | `sam3.1_multiplex.pt`, 3,502,755,717 bytes, SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`. Lives in `%LOCALAPPDATA%\SAM3Roto\models` |

### Dependency notes

- sam3 declares `numpy>=1.26,<2`. We override to `numpy>=2.0` (`[tool.uv] override-dependencies`). The only numpy-1-looking API in the source is `np.bool`, which numpy 2 has again. Confirmed in the B2 spike (numpy 2.5.4).
- torchvision reaches sam3 only through timm, which resolves PyPI's CPU wheel on Windows. The engine extra pins `torchvision==0.25.0` from the cu128 index (B2).
- `sam3.model_builder` does `import pkg_resources` at module level (only `resource_filename`, for the BPE vocab). setuptools 81+ removed `pkg_resources`, so `sam3roto.engine.sam3_compat` registers a stand-in backed by `importlib.resources` when the real one is missing. **Import sam3 only via `sam3_compat.load_model_builder()`**; any `import sam3...` pulls in `model_builder`, so the shim must already be in place. Tests: `tests/unit/test_sam3_compat.py`, `tests/gpu/test_sam3_import.py`.
- sam3 pulls `timm`, `ftfy`, `regex`, `iopath`, `tqdm`, `typing_extensions`, `huggingface_hub`. Licenses are recorded in `docs/decisions/dependencies.md`.

## Offline loading (hard constraint)

- Entry point for SAM 3.1: `sam3.model_builder.build_sam3_multiplex_video_predictor(checkpoint_path=..., ...)`. The PRD's `build_sam3_video_predictor` builds SAM 3, not 3.1.
- **Always pass `checkpoint_path`.** With `checkpoint_path=None` the builder calls `download_ckpt_from_hf(version="sam3.1")` (Hugging Face network call). The adapter must refuse to build without a verified local path.
- `bpe_path` defaults to the tokenizer vocab bundled in the package (`sam3/assets/bpe_simple_vocab_16e6.txt.gz`). No network.
- `use_fa3` defaults to `True` (FlashAttention 3, Hopper only). Pass `use_fa3=False` on Windows and Ampere/Ada GPUs.
- Other builder args: `max_num_objects=16`, `multiplex_count=16`, `use_rope_real=True`, `compile=False`, `warm_up=False`, `session_expiration_sec=1200`, `default_output_prob_thresh=0.5`, `async_loading_frames=True`.

## Requests

`predictor.handle_request(dict)` returns a dict; `predictor.handle_stream_request(dict)` yields dicts.

| Request `type` | Fields (defaults) | Returns |
| --- | --- | --- |
| `start_session` | `resource_path` (JPEG folder or MP4), `session_id` (None, a uuid4 is made), `offload_video_to_cpu` (False), `offload_state_to_cpu` (False; 3.1 has no such mode, True raises; needs compat fix 4 below) | `{"session_id"}` |
| `add_prompt` | `session_id`, `frame_index`, `text`, `points`, `point_labels` (1 pos, 0 neg), `clear_old_points` (True), `bounding_boxes` (**xywh**), `bounding_box_labels`, `clear_old_boxes` (True), `output_prob_thresh` (0.5), `obj_id`, `rel_coordinates` (**True: coordinates in 0..1**) | `{"frame_index", "outputs"}` |
| `add_mask` | `session_id`, `frame_index`, `obj_id`, `mask` (bool HxW) | **Not supported by the 3.1 multiplex model** (raises `NotImplementedError`); see below |
| `remove_object` | `session_id`, `frame_index` (0), `obj_id`, `is_user_action` (True; pass False for programmatic pruning) | `{"frame_index", "outputs"}` |
| `reset_session` | `session_id` | `{"is_success"}` |
| `cancel_propagation` | `session_id` | `{"is_success"}` |
| `close_session` | `session_id`, `run_gc_collect` (True), `clear_cache_threshold` | idempotent |
| `propagate_in_video` (stream) | `session_id`, `propagation_direction` ("both", "forward", "backward"), `start_frame_index`, `max_frame_num_to_track`, `output_prob_thresh` (0.5), `force_tracker_propagation` (False), `evict_cached_frame_outputs` (False) | yields `{"frame_index", "outputs"}`; "both" runs the full forward pass then the full backward pass |

`outputs` (measured in B2, 2048x1152 model frames, N objects): `out_obj_ids` ndarray (N,) int64, `out_probs` (N,) float32, `out_boxes_xywh` (N, 4) float32, `out_binary_masks` (N, 1152, 2048) bool, `frame_stats` (dict `num_obj_tracked`, `num_obj_dropped`; None on the click-only path). Masks come back at model-frame resolution. No logits in `outputs` (see "Logits" below).

Coordinate conventions: the spike sends relative coordinates (the default, `rel_coordinates=True`): points `[[x / W, y / H]]`, boxes `[x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]` from our model-frame `(x0, y0, x1, y1)`. The adapter does the same.

### SAM 3.1 behaviour the adapter must respect (found in B2)

- **Text and box prompts reset the session** (`Sam3MultiplexTracking.add_prompt` calls `reset_state`: "since it's a semantic prompt, we start over"). Clicks made before a text or box prompt are wiped. Order: concept prompt, propagate, then clicks.
- **Detector object ids start at 0** (`max_obj_id` starts at -1). A click with an id the detector already used refines that object. Give click objects ids above `state["tracker_metadata"]["max_obj_id"]`; the adapter maps upstream ids to our `obj_####` ids.
- **Click-only sessions take the tracker-only ("partial") path**: no detector, no keep-alive or hotstart logic, `frame_stats` is None. They need `start_frame_index` on `propagate_in_video` ("No prompts are received" otherwise). Clicked objects report `out_probs` 1.0.
- **Ignored in 3.1:** `output_prob_thresh` (accepted, never read) and `force_tracker_propagation` (dropped by the predictor's signature check). Do not rely on either.
- **Many clicks on one frame make a noisier click output** (session 19 and 20, ELOT0191 person on 1001, `plates/m2/s19/click_sweep.log`, `plates/m2/s20/box/`): 1 click 0.12% of the frame unsure (|logit| < 1) but only the head; 2 positive clicks the whole person, 1.75%, 16 specks, 20 holes; a box around her 1.85%, 3 specks, 28 holes; 16 clicks 10.2%, 26 specks, 304 holes. All clicks in one call give the same mask as one at a time (IoU 1.0), so it is the count, not the refinement from previous logits. Frames tracked from such a frame are clean (0.4 to 1%). **The cause (session 21):** a prompted frame is decoded from the bare image features (`is_init_cond_frame`, no memory), every tracked frame from memory-conditioned features; the click output's logits are soft and carry the image's texture. The adapter therefore stores a prompt's frame tracked from its own memory (decision 0017, below); only corrections keep the click output, and the guide line's hint is for them.
- **No 16-point cap on the multiplex path.** `max_point_num_in_prompt_enc=16` (keep the first 8 and the last 8 points, with a "Too many points" warning) is applied only in `Sam3TrackerPredictor` (`sam3_tracking_predictor.py`); `VideoTrackingMultiplexDemo` stores the attribute but never uses it. Measured (`plates/m2/s20/scripts/point_cap.py`): a 17-point prompt with an extra negative at index 8 gives IoU 0.973 against the 16 clicks without it (a cap would give 1.0), and no warning is logged. Every click, seed click and box corner reaches SAM 3.1.
- **`evict_cached_frame_outputs` does not reduce memory** (B2: 500 frames, 4 objects, same OOM point with and without). The growth is the tracker's per-frame state, not the output cache.
- **The detector processes `batched_grounding_batch_size` frames at once** (builder hardcodes 16, `model_builder.py:1191`). Text and box propagation at 16 needed more than 17.4 GB on the A4500. It is a plain attribute on `predictor.model`, settable after build; see the detector batch table below.
- **Builder kwargs are fixed.** `build_sam3_multiplex_video_predictor` takes only `checkpoint_path, bpe_path, max_num_objects, multiplex_count, use_fa3, use_rope_real, compile, warm_up, session_expiration_sec, default_output_prob_thresh, async_loading_frames`. Detector settings (`hotstart_delay=15`, `new_det_thresh=0.65`, `score_threshold_detection=0.4`, recondition interval) are hardcoded in `model_builder.py` around 1167-1199; PERFORMANCE PRF-R10 to R13 are set as attributes after build (B3, verified by GPU tests). PRF-R09 (`default_output_prob_thresh`) has no effect in 3.1; the engine applies it to the stored logits instead (decision 0006 item 7).

## How the adapter drives SAM 3.1 (B3, decision 0007)

`sam3roto.engine.sam3_adapter.Sam31Adapter`. Probes: `tools/sam3_probe_b3.py` (results in `plates/probe_b3/`, not in git). Tests: `tests/gpu/test_sam31_adapter.py`.

- **Two tracking paths that cannot mix.** Upstream picks the propagation type from `state["action_history"]` (`parse_action_history_for_propagation`): an empty history runs the full detector pass (`propagation_full`, text objects, multiplexed); "add"/"refine" entries run the tracker-only pass for those objects (`propagation_partial`) and merge cached detector outputs. A text prompt followed by a click with no propagation in between therefore tracks only the click object (B3: the 3 headrests appeared on 1 of 60 frames). Clearing the history to force a full pass crashes in `_process_hotstart_gpu` (`N_obj (4) should equal prev_N_obj (3)`): the click object is not in the detector's position-indexed GPU metadata. Removing objects from a detector session desyncs the same metadata. The detector pass also suppresses any track it does not re-detect (`suppress_unmatched_only_within_hotstart=False`, `trk_keep_alive <= 0`), so non-text objects cannot ride along.
- **Object groups.** The adapter keeps its own record of every prompt and rebuilds the upstream session (`reset_session`, then replay) for one group at a time: a text group (one text, `add_prompt(text=...)` on its frame, detections matched to the group's masks by IoU) or the click group (each object's per-frame prompt replayed). `passes(objs)` returns one list per group; the engine propagates each. Before a click-group pass the adapter sets `action_history` to one "add" entry for exactly the requested objects, so the pass is always a tracker pass over them (a stale "partial at frame 0" history would otherwise turn into `propagation_fetch` and read uncached frames). Nothing is ever removed inside a detector session; unwanted detections are just not reported.
- **Click objects are not multiplexed.** Each click-added object gets its own tracker state (`add_sam2_new_points` creates a new state per new object), detector objects share buckets. 3 headrests: 4.4 fps as text objects, 2.1 fps as click objects.
- **Box = tracker corner points.** The tracker's `interactive_sam_prompt_encoder` has the SAM 2 box-corner embeddings (labels 2, 3). Points `[[x0, y0], [x1, y1]]` with labels `[2, 3]`, followed by any clicks on that frame, give one object without a reset. vs click masks: IoU 0.988 (person), 0.993 (headrest); box plus a negative click works. Upstream's `bounding_boxes` is a detector visual exemplar (finds similar things, resets the session) and found nothing for the edge-touching left headrest.
- **Window restarts.** Text group: re-run the text on the restart frame, `match_detections` (mask IoU 0.5 or more, best pairs first) gives each carried object a detection; 100-frame window vs unbroken: IoU 0.997, 0.996, 0.995 at 4.4 fps. Unmatched carried text objects join the click group for that window. Click group: `seed_points` (up to 3 interior points plus one per extra piece), then up to 4 `correction_click`s (centre of the largest error region) until IoU 0.98 with the carried mask on the restart frame: headrests 0.992, 0.991, 0.993 (clicks alone: 0.42 for the middle one, which came back with its seat); person 0.9993 (no correction needed). The mask's box does not help (0.59 for the middle headrest).
- **First refinement on a frame ignores the tracked mask.** In the multiplex demo tracker (`video_tracking_multiplex_demo.py`, `is_refine`), a frame's first refinement passes no previous mask logits (`is_first_refinement`); only later clicks on the same frame refine from the last output. A correction click on a tracked frame therefore relies on memory-conditioned features, and on a frame SAM never tracked in this session (a reopen, a session rebuild) it gets the clicks alone: a lone negative click has nothing to subtract from. Decision 0012 item 3: the first click on a frame that shows a mask is seeded from that mask (restart seed clicks, kept as `_Prompt.seed_points` apart from the artist's clicks) with the artist's clicks on top. Measured in M2.6 (`tools/correction_compare.py`, ELOT0191, one session, frame 1026 tracked and never clicked): a click from memory alone gives a fresh single-click segmentation, so a redundant positive click inside the person gives only the sweater under it (IoU 0.218 with the tracked mask) and a negative click anywhere gives an empty mask; seeded, the same clicks keep the person (IoU 0.978 to 0.988). Propagating on, both come back to the track (IoU about 0.995): the memory of the other frames carries it. In the app the click group is also rebuilt after a propagation, so the correction replays the prompts before its seed (1.25 s click to mask on the A4500 against 0.7 s in a live session). Decision 0012, "Item 3, measured in one session".
- **A prompt's mask from its own memory** (decision 0017, `Sam31Adapter._own_memory`). After `add_prompt`, `add_sam2_new_points` has already consolidated the frame's output and encoded its memory (`tracker.propagate_in_video_preflight(sam2_state, run_mem_encoder=True)`, `sam3_multiplex_tracking.py` near 2997). The adapter takes the object's tracker state (`model._get_sam2_inference_states_by_obj_ids(state, [up_id])`, one per click object) and calls `model.tracker._run_single_frame_inference(inference_state=st, output_dict={"cond_frame_outputs": {f: st["output_dict"]["cond_frame_outputs"][f]}, "non_cond_frame_outputs": {}}, frame_idx=f, batch_size=tracker._get_obj_num(st), is_init_cond_frame=False, point_inputs=None, mask_inputs=None, reverse=False, run_mem_encoder=False)`; it returns `(compact_out, pred_masks)` with `pred_masks` (N, 1, 288, 288) in `st["obj_id_to_idx"]` order and stores nothing. Memory selection (`_prepare_memory_conditioned_features`) puts a cond frame at t_pos `frame - t`, so the frame's own memory sits at 0; filed one frame earlier (as its tracked neighbour sees it) the result is the same (IoU 0.9996 or more), and both equal the frame propagated onto a duplicate of itself (IoU 0.9991 to 0.9998). Measured: 0.02 to 0.04 s; the same clicks again and a later propagation are unchanged (IoU 1.0). A correction is filed as a cond output too (refine path), but the step there drops edge edits, so seeded prompts skip it. `add_all_frames_to_correct_as_cond` is False in the multiplex builder.
- **Click outside an earlier pass works.** Text pass over 0..99, click on 150, propagate 150..189: the click object is tracked on all 40 frames (no stale `tracking_bounds` on the tracker path).
- **Detector frame batch changes masks** (text, 40 frames, vs batch 4): batch 2 worst IoU 0.9991, batch 1 0.988, same objects. PRF-R16 is a Project setting (decision 0006 item 5).
- **Detector settings** (`score_threshold_detection`, `new_det_thresh`, `hotstart_delay`, `recondition_every_nth_frame`, `batched_grounding_batch_size`) are plain attributes on `predictor.model`, read at run time; the adapter sets them after build (PRF-R10 to R13, R16) and the GPU tests check each changes behaviour.
- **Autocast is per thread.** `Sam3MultiplexVideoPredictor.__init__` (and the tracker wrapper) enter bf16 autocast in the constructing thread, and `propagate_in_video` relies on it. The engine runs inference on a worker thread, so the adapter enters `torch.inference_mode()` and `torch.autocast("cuda", torch.bfloat16)` around every call (`_ctx`, which also turns `torch.OutOfMemoryError` into `AdapterOOM`). The model is built outside inference mode, as upstream does.
- **Logits.** Captured by wrapping three methods on the model instance: `tracker.add_new_points` (clicks; the multiplex tracker returns `low_res_masks=None`, so the hook reads `inference_state["output_dict_per_obj"][obj_idx][cond or non_cond][frame]["pred_masks"]`), `_propogate_tracker_one_frame_local_gpu` (tracker pass: `(obj_ids, low_res_masks, scores)`) and `build_outputs` (detector pass: `tracker_low_res_masks_global` in `tracker_metadata_prev["obj_ids_all_gpu"]` order, then `det_out["mask"][new_det_fa_inds]` for `new_det_obj_ids`). All 288x288, keyed by frame (the detector pass yields up to about 31 frames after computing them: hotstart plus postprocess batch). Stored at that size (decision 0007 item 4); `store.logits.upsample` (OpenCV INTER_LINEAR, half-pixel centres) reproduces upstream's `F.interpolate(..., align_corners=False) > 0` masks.
- **Loading.** Background thread: CUDA check (`E_NO_GPU`), weights present and SHA-256 (`E_WEIGHTS`; `core.weights.verify`, cached by path, size and mtime, shared with the app's preflight), `set_per_process_memory_fraction((free - reserve) / total)` (PRF-G04), build with `checkpoint_path` always set, detector settings, logits hooks, one warm-up click on a two-frame temp folder. `info()` answers at once with `state` loading, ready or error.

## Chunk seeding on SAM 3.1 (resolved by decisions 0006 and 0007)

PRD 7 seeds each chunk window with `add_mask` from the previous window's last frame. The predictor-level `add_mask` request only works on the SAM 3 instance-interactivity model (`add_tracker_new_mask`). The 3.1 multiplex tracker has a model-level `Sam3VideoTrackingMultiplexDemo.add_new_masks(inference_state, frame_idx, obj_ids, masks)`, but the predictor does not route to it, and the predictor's model is the `Sam3MultiplexTracking` wrapper (detector plus tracker).

B2 results for the three candidates (window 100-239 of ELOT0191, 1 object, compared with the unchunked run):

1. `add_new_masks` reached through `add_sam2_new_points`: fails an upstream assertion. Not usable without deeper patching.
2. Seeding by points: 3 interior points (distance-transform maxima of the previous mask) give mean IoU 0.9993, worst frame 0.988 (the seed frame), 0.9996 at the window end. Reproduced in two runs. Seeding by the mask's box goes through the detector and needs a smaller detector batch (OOM at 16); an earlier run hit `assert pos_pred_mask.shape[0] == 1` (`sam3_multiplex_base.py:541`), most likely the detector window bug (fix 5). A box prompt also resets the session, so boxes cannot seed several objects in one window. Not retested.
3. No chunking: does not fit 500 frames with 4 objects on 20 GB (OOM near frame 360 at a 17.4 GB cap), with or without `evict_cached_frame_outputs`. `offload_state_to_cpu` does not exist in 3.1.

Shots never exceed 500 frames (user, 2026-10-13). Decision 0006 keeps chunking with click seeding; decision 0007 adds correction clicks and restarts text objects by re-running their text (see "How the adapter drives SAM 3.1").

## Spike results (B2)

Run 2026-10-13 with `tools/sam3_spike.py` (raw results and overlays in `plates/spike_out/`, not in git). Machine: Windows 11 (Shadow cloud PC), NVIDIA RTX A4500 20 GB (sm_86, WDDM, display attached), driver 597.16, 8 vCPU EPYC 7543P. Software: torch 2.10.0+cu128, torchvision 0.25.0+cu128, triton-windows 3.6.0, numpy 2.5.4 (the numpy 2 override works: inference runs), Python 3.12.15. Plate: ELOT0191, 240 frames, model frames 2048x1152 JPEG. `compile=False`, `use_fa3=False`.

### Windows and 3.1 fixes needed before anything ran

All in `sam3roto.engine.sam3_compat`, applied by `load_model_builder()`, covered by `tests/gpu/test_sam3_import.py`:

1. **torchvision CUDA build.** sam3 calls `torchvision.ops.roi_align` on CUDA but gets torchvision only through timm, which resolved PyPI's CPU wheel. `pyproject.toml` now pins `torchvision==0.25.0` from the cu128 index.
2. **Flash-only attention.** `sam3/model/decoder.py:1062` wraps attention in `sdpa_kernel(SDPBackend.FLASH_ATTENTION)`; PyTorch's Windows wheels have no FlashAttention ("No available kernel"). `widen_flash_only_sdpa` allows memory-efficient, then math, when flash is unavailable (same attention; max difference 0.0039 in bf16 on this card).
3. **Click-only masks dropped.** `Sam3MultiplexTracking._build_sam2_output` returned `{}` for frames with no cached detector output, discarding the tracker's masks: the first click returned no object and 238 of 240 propagated frames were empty. `fix_sam2_output_cache_miss` gives it SAM 3's behaviour (`_build_tracker_output`). After the fix: 0 empty frames.
4. **`start_session` always failed.** The predictor passes `offload_state_to_cpu`, which 3.1's `init_state` does not take. `fix_init_state_offload_kwarg` accepts the flag and refuses True.
5. **Text and box propagation crashed on the window's last frame.** The detector's window was one frame short; `fix_detector_window_end` (see "Text prompts and the detector window" below). Also covered by a CPU test in `tests/unit/test_sam3_compat.py`.

### Numbers (A4500, 2048x1152)

| Measure | Value |
| --- | --- |
| Weights SHA-256 check | 8.5 s |
| Model build + load | 16.4 to 26.0 s (disk cache); 3.66 GB allocated, 4.91 GB on the device |
| `start_session` (240 frames, async loading) | 0.10 to 0.21 s |
| First prompt in a fresh process | 1.30 s (one-time warm-up) |
| First click on a frame (NFR-03) | 0.65 to 0.71 s (image features) |
| Further clicks on the same frame | 0.03 to 0.045 s |
| Box prompt | 0.63 to 0.68 s |
| Text prompt | 0.60 to 0.67 s |
| Propagation, 1 click object (NFR-04) | 2.9 to 3.1 fps; peak 9.7 GB allocated, 11.6 GB on the device |
| Propagation, 4 click objects (NFR-04) | 1.9 fps; peak 13.5 GB allocated, 15.7 GB on the device |
| Memory growth during propagation | about 10 MB/frame (1 object), 26 MB/frame (4 objects) |
| 500 frames, 4 objects, unchunked | OOM near frame 360 at a 17.4 GB cap, with or without eviction |
| Determinism | Two sessions, same clicks: identical masks over 40 frames (min IoU 1.0) |
| `offload_video_to_cpu` | Works, no fps cost (2.87 fps, box + click, 60 frames) |

NFR-03 (provisional goal under 1 s after session open) is met for every prompt except the first in a fresh process; the engine should run one warm-up prompt after load. Masks were visually checked on overlays: clean person matte through frame 239 including hands, all 4 click objects (person, two headrests, door speaker) held to the last frame, text "headrest" found all three headrests (0.95 to 0.96).

### GPU memory on Windows

Without a cap, the driver's sysmem fallback let PyTorch reserve 34 GB on the 20 GB card: frames stalled for 20 to 30 s, then a raw `CUDA error: out of memory` (`torch.AcceleratorError`) instead of a catchable OOM. `torch.cuda.set_per_process_memory_fraction((free_at_start - reserve) / total)` makes PyTorch raise `torch.OutOfMemoryError` at the cap, which PRD 7's OOM path needs. This is how the engine should enforce PRF-G04 (VRAM reserve).

### Text prompts and the detector window (fix 5)

Text propagation crashed (`video_tracking_multiplex.py:1322`, `current_vision_feats[-1].expand(-1, B, -1)` on a zero-size batch) because the detector's tracking window is one frame short. The tracker processes `start..start+m` forward and `start-1..start-m` in reverse (`sam3_multiplex_tracking.py:295-297`); both detector paths treat the far end as exclusive (`sam3_multiplex_detector.py:384-402`, `:720-731`). On the window's last frame the batched path slices an empty feature tensor (`:921`); the per-frame path silently reuses the previous frame. Test before the fix: `max_frame_num_to_track=99` crashed after 80 delivered frames, `240` (past the end) ran all 240 frames with all 3 objects. **Fix 5**, `fix_detector_window_end`, passes m+1 clamped to the frames that exist; a CPU property test checks every tracked frame is inside both detector windows in both directions. Box-only sessions had the same bug (the spike's box run escaped it only because a click after the box switched it to the per-frame path).

After the fix (run 7), fresh session, `text="headrest"` (3 objects), 100 frames, 17.4 GB cap:

| `batched_grounding_batch_size` | Steady fps | Peak allocated | Peak on device |
| --- | --- | --- | --- |
| 16 (builder default) | OOM (1.27 GiB) | over 17.4 GB | |
| 8 | OOM (648 MiB) | over 17.4 GB | |
| 4 | 4.44 | 12.5 GB | 15.1 GB |
| 2 | 4.16 | 10.3 GB | 13.4 GB |
| 1 | 3.96 | 9.4 GB | 11.3 GB |

First frame arrives about 9.9 s after the request: the builder's `hotstart_delay=15` holds output for 15 frames and `postprocess_batch_size=16` yields in batches. Text then click (upstream's documented order) works: after the text pass, a click object with id `max_obj_id + 100` (0.03 s, frame 0 features cached) was added, and all 4 objects (3 headrests, door speaker) were tracked to frame 99 (3.0 fps, 11.3 GB peak). Untested: whether a click on a frame outside the earlier full pass reuses stale `tracking_bounds` (`sam3_multiplex_tracking.py:331-334`, set only on full propagation); B3 needs a GPU test for it.

### Logits

Reachable inside the model, not in `outputs`: `_convert_low_res_mask_to_video_res` receives per-object logits (288, 288) float32 (range seen -8.0 to 5.2); `build_outputs` receives `tracker_low_res_masks_global` (1, 288, 288) float32 clamped to -1024..1024. 288x288 is square while plates are not; the adapter stores the logits at 288x288, float16 (decision 0007 item 4), and `store.logits.upsample` resizes them to any plate or crop size with the plate's aspect.
