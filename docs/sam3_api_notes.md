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

- sam3 declares `numpy>=1.26,<2`. We override to `numpy>=2.0` (`[tool.uv] override-dependencies`). The only numpy-1-looking API in the source is `np.bool`, which numpy 2 has again. To confirm in the spike.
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
| `start_session` | `resource_path` (JPEG folder or MP4), `session_id` (None, a uuid4 is made), `offload_video_to_cpu` (False), `offload_state_to_cpu` (False) | `{"session_id"}` |
| `add_prompt` | `session_id`, `frame_index`, `text`, `points`, `point_labels` (1 pos, 0 neg), `clear_old_points` (True), `bounding_boxes` (**xywh**), `bounding_box_labels`, `clear_old_boxes` (True), `output_prob_thresh` (0.5), `obj_id`, `rel_coordinates` (**True: coordinates in 0..1**) | `{"frame_index", "outputs"}` |
| `add_mask` | `session_id`, `frame_index`, `obj_id`, `mask` (bool HxW) | **Not supported by the 3.1 multiplex model** (raises `NotImplementedError`); see below |
| `remove_object` | `session_id`, `frame_index` (0), `obj_id`, `is_user_action` (True; pass False for programmatic pruning) | `{"frame_index", "outputs"}` |
| `reset_session` | `session_id` | `{"is_success"}` |
| `cancel_propagation` | `session_id` | `{"is_success"}` |
| `close_session` | `session_id`, `run_gc_collect` (True), `clear_cache_threshold` | idempotent |
| `propagate_in_video` (stream) | `session_id`, `propagation_direction` ("both", "forward", "backward"), `start_frame_index`, `max_frame_num_to_track`, `output_prob_thresh` (0.5), `force_tracker_propagation` (False), `evict_cached_frame_outputs` (False) | yields `{"frame_index", "outputs"}`; "both" runs the full forward pass then the full backward pass |

`outputs` keys: `out_obj_ids`, `out_probs`, `out_boxes_xywh`, `out_binary_masks` (and `out_centers` on some paths). Shapes and dtypes: to record in the spike.

Coordinate conventions to map in the adapter: our boxes are `(x0, y0, x1, y1)` in model-frame pixels; upstream wants xywh, relative by default. Pass `rel_coordinates=False` or normalize; the spike decides which.

## Open: chunk seeding on SAM 3.1

PRD 7 seeds each chunk window with `add_mask` from the previous window's last frame. The predictor-level `add_mask` request only works on the SAM 3 instance-interactivity model (`add_tracker_new_mask`). The 3.1 multiplex tracker has a model-level `Sam3VideoTrackingMultiplexDemo.add_new_masks(inference_state, frame_idx, obj_ids, masks)`, but the predictor does not route to it, and the predictor's model is the `Sam3MultiplexTracking` wrapper (detector plus tracker).

The spike must establish one of:

1. A supported route to `add_new_masks` through the wrapper's inference state (call it inside `SamAdapter` only), or
2. Chunk seeding by points or a box sampled from the previous window's mask (lossy), or
3. No chunking for 3.1 if memory allows long shots (`offload_state_to_cpu`, `evict_cached_frame_outputs`).

Any of these deviates from PRD 7, so it needs a decision note in `docs/decisions/` before B3 code.

## Spike results (B2)

To fill in: GPU, driver, torch/triton versions, model load time, peak VRAM, single-frame prompt latency (NFR-03), propagation fps at 2048x1152 for 1 and 4 objects (NFR-04), output shapes.
