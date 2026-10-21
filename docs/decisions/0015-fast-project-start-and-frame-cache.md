# 0015: Fast project start and a one-pass frame cache

Date: 2026-10-21 (session 19). Status: **accepted by the owner 2026-10-21** ("Accept 0015 and 0016 as proposed, with the recommended defaults (half-size viewer proxy [...]). Build 0015 items 1 to 5 first, then 0016."). Items 1 to 5 built in session 19 (see "As built"); item 6 stays for later.

## Problem

The owner, during the M2 exit test on the GPU box (2026-10-21):

- "a very long pause creating the project, waiting for the dialogue box to go away and the image to appear in the interface"
- "after I click the image, I should see immediate feedback. The overlay should start asap."
- "When the image loads and there is a caching that happens, can you have the system create a lower res version that will cache quickly, playback quickly and do the cache asap. Maybe we use ffmpeg [...] Then, the files cache for playback and for the model to see. Please investigate the flow used in 3DEqualizer."

## What happens today (measured)

The owner's project `plates/new.s3r` (ELOT0191, 240 UHD half-float DWAA frames), from its engine log and file times:

| Time | What happened |
| --- | --- |
| ? to 09:44:17.6 | Create pressed; the dialog reads 24 sample frames for the exposure (PRD 6 step 2), one at a time |
| 09:44:19.6 to 09:44:47.7 | `session.open` builds all 240 model frames (28 s); clicks are refused until it ends |
| 09:44:19 to 09:45:13.6 | SAM 3.1 loads at the same time: 54 s, about twice its 24 s alone (the GPU test: 24.7 s), because the frame build in the same engine process holds Python's lock while torch and sam3 import |
| 09:44:52 | The owner's first click; its marker shows at once |
| 09:45:15 | First mask, **about 23 s after the click** |

Each stage on this box (8 vCPU, `plates/ELOT0191_pl01_raw_4K_v01`, scratch scripts `time_stages.py` and `ingest_proto.py`, kept in `plates/m2/s19/scripts/`):

| Stage, one UHD frame unless noted | Time |
| --- | --- |
| Read the EXR as float / as half (OpenEXR already uses 8 threads per frame) | 353 / 206 ms |
| OCIO display transform at UHD (what the viewer does for every frame) | 485 ms |
| Viewer frame today: read + OCIO at UHD | about 840 ms |
| Model frame: LUT at UHD, resize to 2048, JPEG q95 | 111 + 12 + 11 ms |
| JPEG decode at 2048 | 17 ms |
| Exposure at Create: read 24 frames one at a time, then the P99 over 200 M pixels | 8.7 s + 8.7 s |
| The same 24 reads on 4 / 8 threads | 3.2 / 2.7 s |

Prototype of one pass per EXR that writes both the model frame and a 1920x1080 viewer proxy:

- The OCIO display transform baked into a 65,536-entry table (one entry per half-float value) gives **exactly** OCIO's result: 0 pixels differ on a real frame. 111 ms at UHD instead of 485 ms.
- First frame alone (model frame and proxy): **0.77 s**.
- Whole shot: **35 s** on 8 threads (6.9 frames/s); 4 threads 63 s; processes no faster than threads (36 s with 8), so decoding the EXRs is the limit on this box, not Python.
- Proxy JPEG: 0.36 MB, decodes in 12 ms (about 80 frames/s on one thread).

## Proposal

1. **Exposure at Create, 17 s to about 3 s, same gain to the bit.** Read the 24 sample frames in parallel as half (half to float is exact, the plate is half), compute each frame's luminance as it arrives, and find the 99th percentile by selection instead of sorting 200 M values. The dialog shows "Measuring exposure: frame 7 of 24". Tested against today's `compute_gain` on the real plate and random data.
2. **One pass over the plate makes both caches** (PRD 8 already lists `cache/viewer/` for display proxies). Each EXR is read once, as half:
   - the model frame, exactly as today (same LUT, resize and JPEG q95, so the model input and `transform_hash` do not change);
   - a viewer proxy: the baked OCIO table, resized to the proxy size (PRF-G14), JPEG q95 4:4:4 like the model frames, in `cache/viewer/<display_hash>/`.

   Order: the frame on screen first, then in to out, then the rest. It runs in its own process at below-normal priority, so the UI (NFR-01) and the model load keep their CPU and Python lock. The timeline shows a cache line (frames cached so far), as Nuke and 3DEqualizer do. The viewer reads a proxy from disk when it exists (12 ms instead of 840 ms) and falls back to the EXR. When playback stops and the zoom needs more pixels than the proxy has, the full-resolution frame replaces it, so the artist still checks edges on the real plate.
3. **No ffmpeg.** It is not installed here; adding it needs the owner's approval and a license check (common Windows builds are GPL); it would decode the same DWAA data, and decoding is the limit, which OpenEXR already spreads over all 8 cores; and the colour transforms would have to be rebuilt as ffmpeg filters while the model input must stay bit-identical. Not measured.
4. **SAM 3.1 starts loading when the app starts**, not when a project opens: the engine is spawned at launch with the machine settings, and the project's settings follow through `engine.configure` (PRD 7). The 24 s load then overlaps the New project dialog and the cache pass, without the cache pass competing for the engine's Python lock.
5. **Feedback at the click.** The marker already draws at once. Add a busy ring at the click until its mask arrives, and while SAM 3.1 is still loading the guide line says the click is queued and about how long the load has left. Once loaded, a click's mask comes back in about 0.07 s (GPU test).
6. **Later, not in this step:** clicks before the whole cache is built (the engine opens its session as soon as the frames around the current frame exist). This changes the engine's windows (decision 0006), so it waits until the steps above are measured end to end. **Built in session 21** at the owner's request (M2 exit test: "I would like to be able to click and see the overlay while the green bar is progressing"); see "Item 6, as built".

Expected, from the measured pieces (not yet measured end to end): Create to the first image about 4 s (was 17 s plus loading); SAM 3.1 ready and the cache complete about 35 to 40 s after Create; a click then gets its mask in well under a second. Today the first mask came about 75 s after Create plus the 17 s exposure read.

## 3DEqualizer

The owner asked how 3DEqualizer does it. Its R7/R8 manual ships with the app and is not online, so these facts come from SDV's tech spec, devblog changelogs and the R8.1 Python reference, plus the older 3D-Equalizer V3 manual for lineage. Items marked "not confirmed" could not be checked.

- **Float footage becomes 8-bit once, per camera** (black and white points, gamma, softclip), baked into its buffers; display controls (gamma, curves) are applied live on top. R8.1 Python: `setCamera8BitColorBlackWhite`, `Gamma`, `Softclip` (https://www.3dequalizer.com/user_daten/sections/tech_docs/txt/py_doc_r8.1.txt). Our model input transform (PRD 6) is the same idea, and item 2's baked display table does the same for the viewer. No OCIO found in 3DE.
- **Buffer compression files:** footage compressed about 10:1 or more (lossy; V3 decodes 8x8-pixel blocks, so a JPEG-like codec, our inference), decompressed on several threads at up to 60 frames/s at 2K, saved to disk (sequence folder, project folder or a custom folder) and read back at up to 100 frames/s (https://www.3dequalizer.com/?site=start&item=tech_spec, https://www.3dequalizer.com/?site=devblog&id=120412_02). **3DE makes them automatically during shot setup; the user supplies neither compressed files nor proxies** (the owner, 2026-10-21, from using it). The public sources found only describe a Playback menu item in a 2015 tutorial and a multithreaded command-line tool, `makeBCFile` (https://www.3dequalizer.com/?site=devblog&id=141017_01), so the research's "made by hand" reading was wrong. Item 2 follows the same flow: made automatically when the project is set up, kept in the project cache (PRF-G09 can put it on a fast drive).
- **Proxies** are set per camera (`setCameraProxyFootage`); as with the compressed buffers, 3DE makes them during shot setup (the owner). Item 2 makes ours the same way.
- **Filling the cache** (V3; 3DE4 not confirmed): "Fill Imagebuffers" loads from the first frame and can be interrupted; frames not loaded yet show black while scrubbing; a low-resolution preview shows while the slider is dragged; when zoomed in, only the visible part is decompressed (https://www.3dequalizer.com/?site=devblog&id=090731_01).

What we take from it: build the cache automatically at shot setup, bake the 8-bit conversion once, keep compressed 8-bit frames on disk, never make the cache a gate before the first frame shows, and let it be interrupted. Our own additions: the frame on screen is cached first, and the same pass writes SAM's model frames. Decoding only the visible region is not needed at 1920 (a whole proxy decodes in 12 ms). JPEG can also decode at 1/2, 1/4 or 1/8 size almost for free, which could serve fast scrubbing later if needed.

## Questions for the owner

1. Build items 1 to 5 as proposed, in that order, each committed green?
2. Viewer proxy size: half (1920 on a UHD plate, 0.36 MB a frame) by default (PRF-G14's default is full today; the presets already use half), with full and quarter still offered?

## As built (session 19)

1. **Exposure:** `io.model_input.GainMeter` keeps the brightest 1% of luminance values as frames arrive (any order, any thread) and interpolates the 99th percentile exactly as `np.percentile` does (numpy 2.5.4's float32 `_lerp`); random tests with ties and bad values match to the bit, and ELOT0191's stored gain is unchanged. `io.new_project.shot_gain` reads the 24 frames six at a time (`GAIN_WORKERS`) after reading their sizes from the headers (`io.exr.data_size`). 17.4 s to 3.7 s on ELOT0191. The dialog counts the frames.
2. **One pass:** `io.plate_cache` (`PassJob`, `run`, `PassProcess`, `PassThread`). Model frames are byte for byte the old builder's (`model_frames.encode`, test against the old code); `model_frames.build` is now a thin in-process wrapper. Proxies in `cache/viewer/<sha1 of plate, display and size>/%05d.jpg`, JPEG q95 4:4:4. `DisplayTransform.half` is OCIO baked into a table over every half value (0 pixels differ on random colours and HDR values). Files are written as `.tmp` and renamed; a pass skips what exists. With SAM 3.1 the engine runs the pass in a child process at below-normal priority that exits when its stdin closes; with the fake adapter (tests) on a thread (`--frame-pass`). `session.open` takes `frame`, `in_frame`, `out_frame`, `proxy`, returns once the model frames exist and reports proxies as `cached`. The viewer reads proxies (`FrameLoader(proxies=)`), falling back to the EXR through the table; the timeline shows a green cache line; PRF-G14 defaults to half (Quality keeps full). Paused and zoomed past the proxy (150 ms at rest), the frame at full resolution replaces it (`FULL` frames).
3. **No ffmpeg.**
4. **Engine at launch:** `MainWindow.start_engine()` from `app.py` (machine settings; log in `%LOCALAPPDATA%\SAM3Roto\logs\engine.log` until a project is open). Opening a project sends the settings that differ with `engine.configure`; one that needs a restart (a project's `max_objects`) gets a new engine.
5. **Feedback:** a marching ring at each click waiting for its mask (`Viewer.set_busy`); `engine.status` reports `loading_s` and `load_s`; the window remembers the load time (`ui.load_time`, `model_load.json`) and the guide line says "Your click is queued: SAM 3.1 is loading (about N s left)".

**Measured end to end** on the A4500 (`plates/m2/s19/scripts/e2e_start.py`, log `plates/m2/s19/e2e_run1.log`): launch, Create at once on ELOT0191, open, click the person on 1001 as soon as clicks are possible.

| | Before (owner's run, `plates/new.s3r`) | After |
| --- | --- | --- |
| Create (exposure) | about 17 s | 3.8 s |
| First image after the dialog closes | after the frame build | 0.7 s |
| Clicks possible (every model frame built) | 28 s after open | 38 s after open (the pass also makes 240 proxies) |
| SAM 3.1 ready | 54 s after open | before the session opened (35.6 s from launch, about 25 s alone) |
| First click to its mask | about 23 s | 1.2 s |
| Create pressed to first mask | about 75 s | about 43 s |
| Viewer cache | each frame on demand (840 ms) | all 240 proxies by 38 s; 12 ms a frame |

The pass slows a concurrent model load by about 10 s (disk and CPU): the GPU UI test, whose project had model frames but no proxies, saw its first prompt at 34.9 s instead of 24.7 s. In the app the model is still ready before the model frames, so the pass is what a first click waits for; item 6 (clicks before the whole cache) is the next step if that wait matters. GPU suite on this code: 21 passed (`plates/m2/s19/gpu.log`), no UI stall over 100 ms.

## Item 6, as built (session 21)

- **`session.open` replies once the frame on screen exists** (the first in the pass's order), not once every model frame exists; `wait: true` keeps the old reply (the CLI). The engine knows the frames' size before any exists (`plate_cache.model_frames_of`, the same as the `meta.json` the pass writes last) and tracks which exist (`server._Frames`, fed by the pass's report thread). `progress` (job `build_frames`) and `cached` keep coming after the reply.
- **A prompt during the pass** opens a session on the frames already made around its frame, without a gap (`_Frames.around`, `Engine.partial`), and always at least the frame and a neighbour: in a one-frame session SAM 3.1's own-memory step reports no object (decision 0017; the first end-to-end run gave an empty mask on 1001 that way). A frame the pass has not reached, and its neighbour, are asked for (`PassProcess.prioritize`: one line on the child's stdin; `PassThread.prioritize`) and made next. Decision 0017 makes a prompt's mask depend only on its own frame, so a short session gives the same mask as a full one.
- **Measured on SAM 3.1** (`plates/m2/s21/scripts/e2e_click_during_build.py`, SAM 3.1 already loaded): clicks work 2.5 s after Create (was about 38 s, when every model frame had to exist), with 4 of 240 frames made; a click on 1001 has its mask 1.3 s later; a click on 1150, far ahead of the pass, 3.7 s; Track 1001-1030 waits until every frame is made (39 s after Create), then runs.
- **The pass schedules for that:** one frame waits beyond the busy workers (was two per worker) and frames are reported as they finish, so a frame asked for starts as soon as a worker is free.
- **A propagation during the pass** waits for every model frame (Esc cancels the wait), then, if the session was a short one, reopens the full window at its start and replays the artist's prompts there (`_whole_session`), so its first window continues from them (decision 0010 item 2) rather than from the stored masks.
- **App:** the shot is open (clicks work) as soon as the reply comes; the model frames' size comes from the reply; the status bar keeps "Building model frames n/N" until the last one, then hides it; while a propagation waits, the guide line says "Tracking ... starts once the frames SAM sees are made (n/N). Esc cancels."; the model view (M) shows a frame once it is made instead of an error.
- **Window folders** record the shot's first frame (`frames.json` `shot_first`), since a window can open before `meta.json` exists.
- **Tests:** `test_plate_cache.py` (a frame asked for goes next, in the thread and the child process; the size before any frame), `test_engine.py` (prompts while the frames are made, a frame ahead made next, propagation waits then replays the prompts; cancelling the wait), `test_ui_guide.py` (a click shows its mask while the frames are made, tracking waits and says so). `--frame-pass-delay S` (engine, tests): the pass makes one frame at a time, S seconds each.
