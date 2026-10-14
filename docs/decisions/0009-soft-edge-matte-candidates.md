# 0009: Soft-edge matte candidates for the B3a spike (PRD 2, 10.1, 16; decision 0004)

Date: 2026-10-14. Status: **proposed** (research note for the project owner, asked for on 2026-10-13; no code changed). Needs the owner's answers to section 9 before B3a runs; the owner deferred them to B3a on 2026-10-14 (ask again before B3a starts). Written by a research agent in session 10 and checked against the repo.

Scope: ways to turn SAM 3.1's hard masks and low-resolution logits into soft alpha (hair, motion blur, defocus, semi-transparency) for per-object alpha and Cryptomatte coverage. Licenses were checked at the source (repo LICENSE files, Hugging Face model cards) on 2026-10-14, with the weights checked separately from the code. Anything that could not be confirmed at the source is marked **unverified**. This is not legal advice.

---

## 1. Summary and recommendation

**What we found**

1. **The current baseline is soft, but not in the right places.** PRD 10.1 option (a) is a sigmoid of SAM's 288x288 logits stretched over the whole frame. On a UHD plate one logit cell covers about 13 x 7.5 plate pixels, so the soft ramp follows the logit grid, not the plate. It blurs edges that should be crisp (car bodies, headrests) and cannot follow hair. Anything that looks at the full-resolution plate should beat it.
2. **Almost every strong learned matting model is non-commercial.** The best 2025-2026 video methods (MatAnyone 2, SAM2Matting, VideoMaMa, GVM, MaGGIe's code) all have non-commercial or academic-only licenses. The PRD's v2 backlog line "ViTMatte or MatAnyone 2 (licenses checked)" is not right: MatAnyone 2 is under the non-commercial S-Lab License 1.0.
3. **"Permissive" image-matting weights are mostly a grey zone.** ViTMatte, BiRefNet-matting, SDMatte and MEMatte have MIT code and MIT or Apache-2.0 tags on the weights, but they were trained on datasets whose terms are research-only or non-commercial. The clearest case is the Adobe Deep Image Matting (Composition-1k) set: another matting project states that models trained on it "can only be used and distributed for noncommercial purposes". The owner needs to set a policy on this before any of them can ship.
4. **LTX Alpha Gen is still the only strong learned option already cleared for commercial use**, but it has no mask input. Gating with the SAM mask removes things LTX picked that SAM did not. It cannot add an object LTX decided was background. On multi-object shots it may only help the "main subject" unless per-object crops change what LTX treats as the subject. B3a should test exactly that.
5. **A non-learned, plate-guided refine is cheap, license-clean, and was never in the plan.** A guided filter (He et al.) or a closed-form matting solve in a thin band around the SAM edge, both driven by the plate, gives image-aligned soft edges and anti-aliasing for hard-surface objects. Motion blur can be handled with the DIS flow the app already computes. This uses OpenCV and SciPy, which are already approved. It should be the bar that LTX has to beat, not the logits sigmoid.

**Recommendation: spike three candidates in B3a, side by side, on the same crops**

| # | Candidate | Why it is in the spike | License status |
| --- | --- | --- | --- |
| 1 | **Plate-guided refine** (guided filter on SAM coverage, optional closed-form solve in a logits trimap band, optional flow motion blur) | The honest baseline. Likely to win outright on hard-surface objects and defocus. Runs inside the existing engine runtime, milliseconds to seconds per frame, no new weights | Clean (OpenCV Apache-2.0, SciPy BSD-3, our own code) |
| 2 | **LTX-2.5 Alpha Gen** (decision 0004, as planned, with the changes in section 8) | Only learned option already approved. Claims hair, fur, smoke, glass. Needs to prove it beats candidate 1 by enough to justify a 22B model, a separate runtime and the build items in 0004 | Approved 2026-10-12 (two clauses for legal to confirm, section 9) |
| 3 | **One dedicated mask-guided matting model, evaluation only**: SAM2Matting (SAM 3 variant) preferred, ViTMatte-S as the alternate | Answers the question "do we need a 22B generative model, or does a small matting model do as well?". SAM2Matting is built on the SAM 3 tracker, takes a mask as 288x288 logits (the same shape we store), crops around the edge internally, and reports about 5 GB at 1080p and under 7 GB at 2160p | **Needs your written approval.** SAM2Matting is CC BY-NC-SA 4.0 (research only). ViTMatte depends on the training-data policy question |

If you approve neither model in row 3, run B3a with candidates 1 and 2 only. If row 3 wins clearly, the next step is a commercial license request to its authors (Fudan for SAM2Matting) or a decision to train our own refiner on cleanly licensed data; it would not ship as is.

Practical bonus: candidates 1 and 3 fit on the current 16 to 20 GB Windows build box, so they can be measured before the RTX 5090 arrives. Only LTX needs the 5090.

---

## 2. Why the current baseline (PRD 10.1 option a) falls short

- SAM 3.1 keeps per-object logits at 288x288 for the whole frame (`docs/sam3_api_notes.md`, "Logits"), and we store them at that size (decision 0007 item 4).
- The 288x288 grid is square while the plate is 16:9, so cells are not square on the plate: about 13.3 px wide and 7.5 px tall at 3840x2160 (my arithmetic).
- `store/logits.py` upsamples bilinearly and applies a sigmoid shifted so 0.5 sits on the mask edge. The result is a smooth ramp whose width depends on how steep the logits are, typically one to a few cells (estimate, not measured). It is the same softness everywhere along the edge.
- So option (a) is a blur, not a matte. Hair strands, motion-blur streaks and defocus falloff come from the plate, and option (a) never looks at the plate at full resolution.
- Option (b) (1 px anti-aliased mask edge) and option (c) (rasterized splines) are crisp but hard.

This is why "Mask edges too hard for final comp" (PRD 16) is rated High likelihood, and why any plate-guided method should do better on day one.

---

## 3. What matters for this app

| Need | Why |
| --- | --- |
| Works on general objects, not just people | ELOT0191 and ELOT0138 are mostly headrests, door parts, appliances, plus people. Most video matting models are trained on humans only |
| Takes our SAM masks, ideally every frame | SAM 3.1 already does selection, tracking, anchors and object IDs. A refiner that re-tracks from a first-frame mask can drift away from SAM and switch identity in multi-person shots |
| Temporal stability | Per-frame image models flicker. Video models use memory or clip windows |
| 2K to 4K plates | Most models run at 1K to 1080p. We need crops around each object, a band around the edge, or tiling, then a plate-guided upscale |
| Licenses | Commercial studio use, no GPL or AGPL linked into the app, no non-commercial weights without written approval |
| Runtime | Windows 10/11, CUDA, RTX 5090 (sm_120 needs CUDA 12.8 builds). The Roto engine is pinned to torch 2.10.0 + cu128; anything else needs its own runtime like the 3D worker (decision 0005) |
| Offline | No downloads at runtime; weights in an internal package with SHA-256 checks |

---

## 4. Comparison table

Legend for "Commercial OK": **Yes** = usable under its own terms. **Approved** = already approved by the owner. **Grey** = permissive tag but training data or init weights carry non-commercial terms; needs an owner policy decision. **No** = non-commercial or academic only; needs written approval and in practice a license from the authors. **Excluded** = GPL.

Speed and memory figures are as published by the source named, on the GPU named, and are not comparable across rows.

| Method | Input | Video | License code / weights | Commercial OK | Windows / runtime risk | VRAM / speed (as reported) | Quality notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **(a) Logits sigmoid** (current) | SAM logits | Yes, follows SAM | Ours / SAM License | Yes | None | Trivial | Soft but grid-shaped; not plate-aligned |
| **Guided filter refine** (He et al. 2010) | SAM coverage + plate | Per frame, follows SAM and plate | OpenCV Apache-2.0 or own NumPy code / none | Yes | None, runs in current runtime | 0.3 s vs 2 min for a matting Laplacian on 6 MP (author ECCV 2010 slides, not re-checked); fast variant over 10x faster (paper) | Image-aligned soft edges, good anti-aliasing and defocus; weak on fine hair over busy backgrounds; edge halos possible |
| **Closed-form matting in a trimap band** (Levin et al.) | Trimap from SAM logits + plate | Per frame | Own code on SciPy (BSD-3), or PyMatting MIT | Yes | Low; CPU only in PyMatting | Seconds per frame expected for a band (**unverified**, measure) | Better than guided filter on hair against smooth backgrounds; fails on busy backgrounds and glass |
| **Flow motion blur** (DIS flow vector blur of coverage) | SAM coverage + flow | Yes | Our code (OpenCV already approved) | Yes | None | Cheap | Adds shutter blur to hard-surface objects; synthetic, not read from the plate |
| **LTX-2.5 Alpha Gen** | RGB only, empty prompt; no mask | Yes, 8n+1 windows, at most 121 frames | LTX Community License (repo root LICENSE also covers code) / LTX-2.x Community License | **Approved** (under 10M USD revenue) | Medium: separate runtime likely (transformers 5.8 to 5.15) | 22B; weights about 19 to 22 GB; max 1920x1088 input; "H100/B200-class" for full HD 145 frames | Claims hair, fur, smoke, glass; Beta; no benchmarks; docs say check motion blur and translucency |
| **SAM2Matting** (ECCV 2026, SAM 3 variant) | First-frame mask as 288x288 logits, points, box, text | Yes, SAM 2/3 tracker memory | CC BY-NC 4.0 file, README says CC BY-NC-SA 4.0 / same; checkpoint also contains SAM 3 weights | **No** | Medium: own runtime (torch 2.8.0 pin, vendored sam2/sam3); TensorRT only in optional compiled mode | 4.91 GB, 9.07 fps at 1080p; 6.3 to 6.9 GB at 2160p (A6000, own paper) | Best published V-HIM60 Hard numbers (MAD 14.37); ROI-based fine detail; general objects shown qualitatively only |
| **MatAnyone 2** (CVPR 2026) | First-frame mask only | Yes, memory | S-Lab License 1.0 (non-commercial) / no tag, presumably same | **No** | Low: uv.lock pins torch 2.10.0+cu128 with win_amd64 wheels; GUI deps need trimming | 13.67 GB, 9.93 fps at 1080p; OOM at 2160p on 48 GB (SAM2Matting paper) | Best in its own paper on human sets; human-only; identity switching reported in multi-person shots |
| **MatAnyone** (CVPR 2025) | First-frame mask; API accepts masks on later frames | Yes, memory | S-Lab License 1.0 / no tag | **No** | Low to medium | 14.16 GB, 11.29 fps at 1080p; OOM at 4K | Human-only; superseded by v2 |
| **VideoMaMa** (CVPR 2026) | Per-frame binary masks | Yes, SVD clips (16 frames default) | CC BY-NC 4.0 / Stability AI Community License (free only under 1M USD revenue) | **No** | High: flash_attn and deepspeed in setup.py; torch 2.4 cu124 | "80 GB+" natively (third party) | Strong on SAM2-mask input; general objects claimed; no 4K output |
| **MaGGIe** (CVPR 2024) | Per-frame instance masks | Yes, bidirectional | CC BY-NC 4.0 / HF tag CC-BY-4.0 (conflict) | **No** (code); weights need legal review | Medium to high: spconv on sm_120 unverified, mmcv 1.5 | Not reported; short side 576 at test | Human-focused; weakest of the video set on real footage (CRGNN MAD 9.50) |
| **GVM** (SIGGRAPH 2025) | RGB only | Yes, SVD | "2-clause BSD for academic usage" / no license; SVD-derived | **No** | Medium: torch 2.6 pin, no sm_120 | About 80 GB (third party) | Human-centric; MatAnyone 2 authors report blurry hair |
| **RVM** | RGB only | Yes, recurrent | GPL-3.0 / not stated | **Excluded** | Low | 154 fps at 4K on RTX 3090 | Human-only, cannot pick an object |
| **UniVidX / UniVid-Alpha** (SIGGRAPH 2026) | RGB only | Yes, 21 frames | Apache-2.0 / Apache-2.0 (Wan2.1 base Apache-2.0) | Yes on paper; training data VideoMatte240K terms **unverified** | Medium | 480p, 21 frames; about 9 min per clip on a 5090 (third party, **unverified**) | Too low-res and no mask input; not a fit |
| **ViTMatte** (S and B) | Image + trimap | Per frame | MIT / apache-2.0 tag; trained on Composition-1k (Adobe DIM, research only); B also uses MAE init (CC BY-NC 4.0) | **Grey** (S), **No/Grey** (B) | Low via the transformers port (pure PyTorch); high via the original repo (detectron2) | 2048x2048: 20.3 GB, 6.8 GB with grid attention (paper); about 25 GB at 4K (third party) | Strong on fine detail with a good trimap; flicker risk; crop or band needed at 4K |
| **Matte Anything** | SAM mask to trimap to ViTMatte-B | Per frame | MIT / inherits ViTMatte-B, SAM v1, GroundingDINO | **Grey/No** | High (detectron2, GroundingDINO build) | 668 ms on V100 | Our same recipe; easy to reproduce with transformers ViTMatte |
| **MEMatte** (AAAI 2025) | Image + trimap | Per frame | MIT stated in README, no LICENSE file / Google Drive, DIM-trained | **Grey** | High (detectron2) | 0.71 to 1.49 GB; claims 4K on a GTX 1060 | ViTMatte-level quality at much lower memory; good for UHD bands |
| **SDMatte / LiteSDMatte** (ICCV 2025) | Mask, box or points | Per frame | MIT / mit tag; SD 2 base (OpenRAIL++-M, **unverified** at source); DIM-trained | **Grey** | High (detectron2, torch 2.2) | 1.0 s / 0.37 s per 1K image (H20) | Best mask-prompt numbers in its paper (AIM-500 SAD 14.53); 1K only |
| **BiRefNet-matting** (incl. HR and dynamic) | Image only (crop to pick object) | Per frame | MIT / mit tag; trained incl. D646 and PPM-100 (non-commercial) | **Grey** | Low (pure PyTorch) | 3.5 GB, 58 ms at 1024 (RTX 4090, FP16); HR variant 2048 | Salient-object matting, no mask guidance |
| **MAM** (Matting Anything) | SAM v1 features + prompt | Per frame | MIT / not stated; data tainted | **Grey** | Medium (torch 1.13, GroundingDINO) | 200 ms on V100; 1024 only | Weak on fine detail (MicroMat-3K) |
| **ZIM** (ICCV 2025) | Points or box | Per frame | CC BY-NC 4.0 / cc-by-4.0 tag (conflict); SA-1B research only | **No** | Low to medium (onnxruntime-gpu on sm_120 **unverified**) | 188 to 373 ms on V100 at 1024 | Good fine structure for a promptable model |
| **SEMat, MGMatting** | Box-mask / coarse mask | Per frame | CC BY-NC | **No** | High | n/a | Not considered further |
| **AEMatter** | Trimap | Per frame | GPL-2.0, non-commercial models | **Excluded** | High | 10 GB+ | Not considered further |
| **CorridorKey** (2026) | Green/blue screen plate + coarse alpha hint | Per frame (**unverified**) | Corridor Key Licence 1.0 (CC BY-NC-SA 4.0 plus terms) | **No** for app integration ("separate written agreement") | Low (Windows installer, CUDA 12.8) | About 10 GB at 2048 | Linear EXR in and out, 4K aware; only for screen shots |

Not usable at all (no code released): "Segment and Matte Anything" (SAMA, arXiv 2601.12147, image only), Mask2Alpha (arXiv 2502.17093), RenderMatte (arXiv 2608.08487). Also checked and not a fit: Generative Omnimatte (Apache-2.0 code, but weights unlicensed and 384 to 480p), OmnimatteZero (non-commercial), SHI-Labs VIM (MIT, 2023, old torch, weights license unstated).

**Published quality numbers, for orientation only.** All are human benchmarks, each paper favors its own method, and none includes LTX.

| Benchmark (lower is better) | SAM2Matting-SAM3 | MatAnyone 2 | MatAnyone | MaGGIe | GVM | RVM |
| --- | --- | --- | --- | --- | --- | --- |
| V-HIM60 Hard, MAD (SAM2Matting paper, multi-person) | 14.37 | 45.75 | 30.09 | 21.23 | n/a | n/a |
| YouTubeMatte 1080p, MAD (MatAnyone 2 paper) | n/a | 1.61 | 1.99 | 2.37 | 2.68 | 4.37 |
| CRGNN real footage, MAD (MatAnyone 2 paper) | n/a | 4.24 | 5.76 | 9.50 | 5.03 | 5.98 |

The V-HIM60 Hard row is the one that resembles our problem (several people, per-object mattes): first-frame-mask methods drop sharply there, which matches the identity-switch reports on MatAnyone 2. Methods that keep using per-frame guidance hold up better. Our SAM 3.1 masks are per-frame guidance we already have.

---

## 5. Shortlisted methods

### 5.1 Candidate 1: plate-guided refine (no new model)

**What it is.** Three small, classic image-processing steps, each optional, run per object on a crop around its SAM box:

1. **Trimap from SAM logits.** Sure-foreground where the coverage is near 1 and inside the eroded mask; sure-background where it is near 0 and outside the dilated mask; an "unknown" band in between. Band width in plate pixels, scaled from the logit cell size (about one to two cells, so about 10 to 30 px at UHD; tune in the spike).
2. **Guided filter** ("guided feathering" in He et al.'s paper): filter the SAM coverage using the plate itself as the guide. The edge snaps to real colour edges in the plate, so hair tips, defocus falloff and anti-aliasing come from the image. Optionally replace it, inside the band only, with a **closed-form matting solve** (Levin et al.), which is slower but better on hair against smooth backgrounds.
3. **Motion blur from flow.** The splines module already computes DIS optical flow. Smearing the coverage along the flow by the shutter (for example 180 degrees = half a frame) gives a believable motion-blur edge for hard-surface objects. Use it only where the plate shows blur, or as an artist toggle.

**Inputs.** Plate (through the PRD 6 model-input transform, but at full crop resolution and lossless, not JPEG q95), SAM coverage or logits, optional flow.

**Video.** Per frame, but it follows two stable inputs (SAM and the plate), so flicker should be low. The approved temporal logits smoothing (0008 approval 2) helps directly.

**Resolution.** Native plate resolution. The guided filter is a handful of box filters; the closed-form solve is restricted to the band, so cost scales with edge length, not area.

**License.** Clean. OpenCV core has `boxFilter`; the guided filter is also in `opencv-contrib` (Apache-2.0), but installing `opencv-contrib-python-headless` would replace our `opencv-python-headless` (the packages must not be mixed), so writing the filter ourselves (about 30 lines) is simpler. The closed-form solve can be written on SciPy's sparse conjugate gradient (already a dependency). PyMatting (MIT, needs numba) is a ready-made alternative and a good reference to port from; adding it would need your approval.

**Runtime.** Inside the current engine runtime, or even in `export` on CPU (it needs no torch). No separate venv, no weights, no VRAM budget beyond the plate crop. Could run on GPU in the engine with torch if CPU time is too high.

**Expected quality.** Good: anti-aliased edges on hard-surface objects, defocused edges, motion blur on rigid objects (with the flow step), short hair against plain backgrounds. Weak: fine flyaway hair against busy backgrounds, semi-transparent materials (glass, smoke, fabric), and places where foreground and background colours match (guided filters bleed there). Known artifact: halos when the band is too wide.

**Cost and risk.** Low. Small engineering effort (days, not weeks). Deterministic, testable on CPU with `tools/make_synthetic.py`.

**Integration.** Simplest of all candidates: it can be a new coverage source (for example `"refined"`) computed at export time from data we already store (logits, masks, plate), so it needs no new table, no file format change and no migration. Holdouts, layer order, alpha and Cryptomatte writers stay unchanged.

### 5.2 Candidate 2: LTX-2.5 Alpha Gen (decision 0004)

**What it is.** A 22B video diffusion model with an IC-LoRA that turns an RGB clip into a grayscale matte of the "main subject". Released 2026-09-28, labelled Beta.

**Inputs.** RGB only, empty prompt. The docs say it "does not support prompt- or mask-based subject selection". No other matting-related LTX IC-LoRA exists as of today (the Clean-Plate IC-LoRA also takes no mask).

**Video.** Clips of 8n+1 frames, 121 or fewer recommended, over 145 unsupported; no built-in chunking.

**Resolution.** Input at most 1920x1088, sides divisible by 32. The CLI example passes width and height at twice the source size because the stage-1-only path returns half the requested size (docs). 4K is not supported, so crops above the cap are downscaled, then guided-upscaled (0004 item 5).

**Output.** Alpha only, no foreground colour. The reference CLI writes an MP4, which is 8-bit and lossy; our adapter must take the decoded float frames before any video encoding. Fine detail is also limited by the video VAE (the model never sees the plate at full resolution).

**License.** LTX-2.x Community License Agreement dated 2026-08-11, approved by you on 2026-10-12. Two items for legal to confirm, since the license text was updated after decision 0004 was written: (1) the 10M USD threshold counts affiliates together (section 1.6); (2) the Acceptable Use Policy, item 5, prohibits disseminating content "without expressly and intelligibly disclaiming that the information and/or content is machine generated". Whether a matte inside a delivered comp counts is a legal question. The repo's root LICENSE is the same community license, so the pipeline code is also under it, not Apache (covered by the same approval). The 12B text encoder is "Gemma 4 12B, fine-tuned for LTX"; Gemma 4 itself is Apache-2.0 and we never ship it (0004 caches the empty-prompt tensor).

**Runtime.** `ltx-core` requires torch~=2.7 (2.10 satisfies it) but transformers 5.8 to 5.15, which will likely clash with other stacks, so a separate runtime as 0004 expects. SDPA attention, no xformers; the optional natten extra is Linux-only.

**Expected quality.** The owner's own tests found it far better than SAM 3 on the main subject. No published benchmarks. The docs ask for review of "fine edges, translucent materials, motion blur, occlusion, and cuts".

**Main risk for this app.** Gating is a multiply: `ltx_matte * dilate(sam_mask)`. It removes what LTX chose that SAM did not, but if LTX decides an object is background, the gated result for that object is empty. For secondary objects (headrests, door speaker, microwave) this may happen on every frame. Tight per-object crops (0004 item 2) may make each object the "main subject"; that is the most important thing for B3a to measure. A per-object, per-frame fallback to candidate 1 is needed wherever LTX's matte misses the SAM mask.

**Cost.** Highest of the three: 22B weights (about 19 to 22 GB), SAM and LTX swap on the GPU, a separate runtime, plus 0004 build items 1 to 5 (crop path, 8n+1 planner, `mattes` table with migration, export source). Time per 121-frame chunk is not published; B3a measures it.

### 5.3 Candidate 3 (needs written approval): a dedicated mask-guided matting model, evaluation only

**Preferred: SAM2Matting, SAM 3 variant** (FudanCVL, ECCV 2026).

- **What it is.** The SAM 2/SAM 3 video tracker with small matting heads added: a region detector finds edge pixels and a progressive alpha predictor refines them at three scales. Trained on image matting data only; the tracker supplies temporal consistency.
- **Inputs.** The SAM 3 script takes one first-frame mask, converts it to logits of plus or minus 10, resizes to 288x288 and calls `add_new_mask`, then propagates. Points, boxes and text are also supported. Injecting our SAM 3.1 mask on more frames (anchors) is plausible through the same call but **unverified**.
- **Why it fits.** Same model family and mask format as our engine; region-based detail, so memory stays low at 2160p; general objects shown (butterflies, roots, water), though only human sets were measured.
- **Numbers.** V-HIM60 Hard MAD 14.37 vs MaGGIe 21.23, MatAnyone 30.09, MatAnyone 2 45.75; 4.91 GB and 9.07 fps at 1080p, 6.3 to 6.9 GB at 2160p on an A6000 (its own paper).
- **License.** LICENSE file is CC BY-NC 4.0; README and model card say CC BY-NC-SA 4.0, "for non-commercial research use only", with a contact address for other uses. The checkpoint also contains SAM 3 backbone and tracker weights (SAM License). Training data includes Distinctions-646, whose terms are non-commercial, and other sets not checked. **Needs your written approval even for internal evaluation; shipping needs a commercial license from the authors.**
- **Runtime.** Own venv: torch 2.8.0, vendored `sam2/` and `sam3/` folders (separate from our pinned sam3), bf16. TensorRT is only used with `--compiled`; skip that on Windows. Whether it runs unchanged on torch 2.10 is **unverified**. It needs triton for sam3, which on Windows means triton-windows, as in our engine.
- **Caveat.** It runs its own tracker, so its matte can drift from our SAM 3.1 masks; gate it with the dilated SAM mask exactly as for LTX.

**Alternate: ViTMatte-S** (hustvl), through the Hugging Face transformers port (pure PyTorch, no detectron2), driven by the candidate-1 trimap. This is the PRD's own v2 idea and the Matte Anything recipe. MIT code, apache-2.0 tag on the weights, but trained on Composition-1k (Adobe DIM). Use the S model (DINO init, Apache-2.0); the B models start from MAE weights, whose license is CC BY-NC 4.0. Per frame, so expect flicker and test it. Memory is high at full resolution (global attention): run it only on a band or crop, fp16. MEMatte (MIT stated, same family, under 1.5 GB) is the memory-efficient version, but it needs detectron2 and has the same data issue.

**Why not MatAnyone 2 for row 3.** It is the easiest to install (its lock file pins exactly torch 2.10.0+cu128 with Windows wheels), but it is human-only, first-frame-mask-only, runs out of memory at 2160p without crops, has identity-switch reports with several people, and is under the same kind of non-commercial license. It is a reasonable second choice if the spike only cares about the ELOT0191 person.

---

## 6. Methods not shortlisted, and why

- **VideoMaMa**: the closest technical match (takes per-frame masks, general objects), but code CC BY-NC 4.0, weights under the Stability AI Community License (free only under 1M USD revenue, counted with affiliates; enterprise license at Stability's discretion), about 80 GB natively (third-party report), flash_attn and deepspeed dependencies, no 4K output. A commercial-use question on its GitHub (issue 23) is unanswered. Its fine-tuned SAM2-Matte and MA-V dataset are not released.
- **GVM, RVM**: no mask input, human-only. GVM is academic-only and trained partly on BEDLAM (non-commercial); RVM is GPL-3.0.
- **MaGGIe**: per-frame masks fit well, but human-focused, 576 px short side, code CC BY-NC 4.0. The weights on Hugging Face are tagged CC-BY-4.0, which conflicts with the code license; only worth legal time if nothing else works.
- **MatAnyone (v1)**: superseded by v2, same license.
- **ZIM, SEMat, MGMatting**: non-commercial code.
- **SDMatte, MAM, Matte Anything, MattePro, DiffMatte, MEMatte**: grey-zone weights plus detectron2 or old-torch Windows risk; per frame; 1K for most. MEMatte is the one to remember if a trimap model is ever approved, for its low memory at 4K.
- **BiRefNet-matting**: easy to run, MIT, but picks the salient object itself and takes no mask; grey-zone training data.
- **UniVidX, Generative Omnimatte, OmnimatteZero**: low resolution and no hair-level matting, or non-commercial.
- **CorridorKey**: excellent for green or blue screen plates, linear EXR in and out, 4K aware, and it takes exactly the kind of coarse mask SAM produces. Its licence allows processing footage for commercial projects but requires a written agreement to build it into software. Worth a separate conversation only if screen shots are a large share of the work.

---

## 7. Integration: what every candidate shares

Most of decision 0004's build list is not LTX-specific. If any learned candidate wins, the same pieces are needed:

1. **Per-object crop** (0004 item 2): stabilized box from the SAM track, plate through the PRD 6 transform at full resolution and lossless, padded as the model needs. For SAM2Matting and ViTMatte the crop can stay at plate resolution (they handle 2K to 4K in bands); LTX needs the 1920x1088 cap.
2. **Gating** by the dilated SAM mask, plus a **fallback** to candidate 1 where the learned matte misses the SAM mask (recall check per object and frame). Without it, a learned model's misses become holes in the alpha.
3. **Storage** (0004 item 4): a `mattes` table (object, frame, version, crop box, scale, float16 zstd, job), schema version bump, migration and fixture. Candidate 1 does not need it (computed at export).
4. **Export** (0004 item 5): a coverage source next to `logits`, `mask` and `splines` in `export/shot.py`. Holdouts and front-to-back layer order (`remaining *= 1 - c`) already work with soft coverage, so the Cryptomatte and alpha writers stay as they are.
5. **Adapter**: name `MatteAdapter` for the job, not for LTX, so backends (`GuidedRefine`, `LtxAlphaGen`, optionally one more) plug into the same crop, gate, store and export path, with `FakeMatteAdapter` for CPU tests.
6. **Splines stay hard** (0004 "never vectorize the soft matte"). For spline users the soft edge comes from the host: Nuke Roto has per-shape feather (with falloff options meant for matching motion-blurred content) and per-shape motion blur with shutter controls; Silhouette has equivalents.

For the B3a spike itself, none of this needs to be built: offline scripts that write per-object EXR mattes for the same crops are enough for the Nuke comparison.

---

## 8. Suggested changes to the B3a test plan

1. **Add candidate 1 as the baseline** next to option (a). LTX must beat candidate 1, not just option (a).
2. **Test secondary objects, not only the hero.** ELOT0191 headrests and door speaker, ELOT0138 appliances, alongside the person. For each object, record LTX "recall": the share of SAM-mask pixels where the LTX matte is above 0.5, with a full-frame run and with a tight per-object crop. This tells us whether cropping makes Alpha Gen usable per object.
3. **Take LTX output as float**, before any MP4 encoding.
4. **Check the empty-prompt cache and the 2x-size CLI convention** (docs) on the real crop sizes, and record peak VRAM, time per 121-frame chunk, INT8 vs NVFP4 (as 0004 already plans).
5. **Add a plate with real hair and real motion blur.** Neither ELOT shot is a strong hair test. If no such internal plate exists yet, that is one of the "three real test plates" (PRD 16 open decision).
6. **Add an objective synthetic test.** Extend `tools/make_synthetic.py` to render motion blur and defocus into a soft ground-truth alpha, then report MAD and gradient error per candidate. This gives numbers for hard-surface blur (not hair) without hand-made ground truth.
7. **Measure flicker:** mean frame-to-frame alpha change inside the edge band on static parts of each object.
8. **Measure spill:** soft coverage outside the dilated SAM mask after gating (should be zero) and how often the fallback triggers.
9. **Judge in Nuke** with each matte over a contrasting background and as a Cryptomatte pick, per 0004.
10. **Run candidates 1 and 3 on the current build box now** (they need about 5 to 7 GB); keep the 5090 for LTX.

---

## 9. Open questions for the owner

1. **Training-data policy.** Do we accept weights tagged MIT or Apache-2.0 when they were trained on research-only or non-commercial datasets (ViTMatte-S on Adobe Composition-1k; BiRefNet-matting on Distinctions-646 and PPM-100; SDMatte, MEMatte)? Or do we treat them like non-commercial weights? This decides whether ViTMatte-S is a shippable option.
2. **Evaluation-only use of a non-commercial model.** May B3a run SAM2Matting (CC BY-NC-SA 4.0 plus SAM License) on internal plates, nothing shipped, so we know whether a small dedicated model rivals LTX? If it wins, are you willing to ask its authors for a commercial license?
3. **LTX license follow-ups for legal**: affiliates counted toward the 10M USD threshold, and AUP item 5 (machine-generated disclosure) applied to mattes in delivered work. Also section 6 asks for reasonable efforts to use the latest LTX-2.x version, which interacts with our pinned weights.
4. **Correct PRD v2 backlog item 1.** It says "ViTMatte or MatAnyone 2 (licenses checked)". MatAnyone 2 is non-commercial (S-Lab License 1.0), and ViTMatte depends on question 1. Shall I note this in a decision record?
5. **Candidate 1 dependencies.** Write the guided filter and closed-form solve ourselves on OpenCV and SciPy (no new dependency), or approve PyMatting (MIT, adds numba)?
6. **Default coverage.** If candidate 1 beats option (a) in B3a, should it become the default coverage source (a PRD 10.1 change)?
7. **Foreground colour.** Hair only looks right in comp with an edge-extended (unpremultiplied) foreground, not just alpha. Do artists want the app to export one (a new output, so a format version bump), or will they handle it in Nuke?
8. **Test plates.** Is there an internal plate with hair against a busy background and real motion blur that we may use for B3a?
9. **Green-screen work.** Are screen shots common enough to justify asking Corridor Digital about a CorridorKey integration agreement?

---

## 10. Sources

Repo (read 2026-10-14): `docs/decisions/0004-ltx-alpha-gen-matte.md`, `docs/PRD.md` sections 2, 10.1, 16, `docs/decisions/dependencies.md`, `docs/sam3_api_notes.md` ("Logits"), `src/sam3roto/store/logits.py`, `src/sam3roto/export/shot.py`.

LTX-2.5 Alpha Gen
- Model card: https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen
- Docs: https://docs.ltx.io/open-source-model/vfx-post-production/alpha-gen
- Repo and README (Gemma 4 12B encoder, install): https://github.com/Lightricks/LTX-2
- License (LTX-2.x Community License, 2026-08-11): https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x and root https://raw.githubusercontent.com/Lightricks/LTX-2/main/LICENSE
- Acceptable Use Policy: https://static.lightricks.com/legal/ltx-acceptable-use-policy.pdf
- ltx-core requirements: https://raw.githubusercontent.com/Lightricks/LTX-2/main/packages/ltx-core/pyproject.toml
- Clean-Plate IC-LoRA (no mask input): https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Clean-Plate
- Gemma 4 under Apache-2.0: https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html

Video matting
- SAM2Matting: https://github.com/FudanCVL/SAM2Matting, license https://raw.githubusercontent.com/FudanCVL/SAM2Matting/main/LICENSE, weights https://huggingface.co/FudanCVL/SAM2Matting, paper https://arxiv.org/abs/2606.27339, project https://henghuiding.com/SAM2Matting/, SAM 3 script https://raw.githubusercontent.com/FudanCVL/SAM2Matting/main/inference_video_sam3.py, requirements https://raw.githubusercontent.com/FudanCVL/SAM2Matting/main/requirements.txt
- MatAnyone 2: https://github.com/pq-yang/MatAnyone2, license https://raw.githubusercontent.com/pq-yang/MatAnyone2/main/LICENSE.txt, weights https://huggingface.co/PeiqingYang/MatAnyone2, paper https://arxiv.org/abs/2512.11782 (tables in https://arxiv.org/html/2512.11782v2), lock file https://raw.githubusercontent.com/pq-yang/MatAnyone2/main/uv.lock, issues https://github.com/pq-yang/MatAnyone2/issues/19 and https://github.com/pq-yang/MatAnyone2/issues/17
- MatAnyone: https://github.com/pq-yang/MatAnyone, license https://github.com/pq-yang/MatAnyone/blob/main/LICENSE, paper https://arxiv.org/abs/2501.14677, 4K OOM issue https://github.com/pq-yang/MatAnyone/issues/50
- VideoMaMa: https://github.com/cvlab-kaist/VideoMaMa, license https://github.com/cvlab-kaist/VideoMaMa/blob/main/License.md, weights https://huggingface.co/SammyLim/VideoMaMa, paper https://arxiv.org/abs/2601.14255, commercial-use issue https://github.com/cvlab-kaist/VideoMaMa/issues/23
- Stability AI Community License: https://stability.ai/community-license-agreement
- GVM: https://github.com/aim-uofa/GVM, paper https://arxiv.org/abs/2508.07905, BEDLAM license https://bedlam.is.tue.mpg.de/license.html
- MaGGIe: https://github.com/hmchuong/MaGGIe, license https://raw.githubusercontent.com/hmchuong/MaGGIe/main/LICENSE.md, weights https://huggingface.co/chuonghm/maggie-video-vim2k5-cvpr24, paper https://arxiv.org/abs/2404.16035
- RVM: https://github.com/PeterL1n/RobustVideoMatting
- UniVidX: https://github.com/houyuanchen111/UniVidX, paper https://arxiv.org/abs/2605.00658
- Generative Omnimatte: https://github.com/gen-omnimatte/gen-omnimatte-public
- OmnimatteZero: https://github.com/dvirsamuel/OmnimatteZero
- SHI-Labs VIM: https://github.com/SHI-Labs/VIM
- SAMA (no code): https://arxiv.org/abs/2601.12147
- CorridorKey: https://github.com/nikopueringer/CorridorKey, licence https://raw.githubusercontent.com/nikopueringer/CorridorKey/main/LICENSE

Image matting
- ViTMatte: https://github.com/hustvl/ViTMatte, weights https://huggingface.co/hustvl/vitmatte-small-composition-1k, transformers docs https://huggingface.co/docs/transformers/model_doc/vitmatte, paper https://arxiv.org/abs/2305.15272
- Adobe DIM training-data statement (FBA Matting README): https://github.com/MarcoForte/FBA_Matting (the Adobe agreement itself could not be opened: **unverified** at source)
- MAE license (CC BY-NC 4.0): https://github.com/facebookresearch/mae; DINO (Apache-2.0): https://github.com/facebookresearch/dino
- Matte Anything: https://github.com/hustvl/Matte-Anything, paper https://arxiv.org/abs/2306.04121
- Matting Anything (MAM): https://github.com/SHI-Labs/Matting-Anything, paper https://arxiv.org/abs/2306.05399
- ZIM: https://github.com/naver-ai/ZIM, weights https://huggingface.co/naver-iv/zim-anything-vitl, paper https://arxiv.org/abs/2411.00626
- SDMatte: https://github.com/vivoCameraResearch/SDMatte, paper https://arxiv.org/abs/2508.00443
- SEMat: https://github.com/XiaRho/SEMat
- MEMatte: https://github.com/linyiheng123/MEMatte, paper https://arxiv.org/abs/2412.10702
- MattePro: https://github.com/ChenyiZhang007/MattePro
- DiffMatte: https://github.com/YihanHu-2022/DiffMatte
- AEMatter: https://github.com/aipixel/AEMatter
- BiRefNet: https://github.com/ZhengPeng7/BiRefNet, matting weights https://huggingface.co/ZhengPeng7/BiRefNet-matting
- MGMatting: https://github.com/yucornetto/MGMatting
- Mask2Alpha (no code): https://arxiv.org/abs/2502.17093
- RenderMatte (no code): https://arxiv.org/abs/2608.08487
- Dataset terms: Distinctions-646 https://github.com/wukaoliu/CVPR2020-HAttMatting, PPM-100 https://github.com/ZHKKKe/PPM, SA-1B https://ai.meta.com/datasets/segment-anything/

Classic methods and hosts
- Guided filter (He, Sun, Tang): https://people.csail.mit.edu/kaiming/eccv10/index.html and TPAMI version https://people.csail.mit.edu/kaiming/publications/pami12guidedfilter.pdf
- Fast guided filter: https://arxiv.org/abs/1505.00996
- OpenCV contrib license (Apache-2.0): https://github.com/opencv/opencv_contrib/blob/4.x/LICENSE; package note on not mixing OpenCV wheels: https://pypi.org/project/opencv-contrib-python-headless/
- PyMatting (MIT; closed-form, KNN and other solvers; CPU alpha, GPU foreground only): https://github.com/pymatting/pymatting, https://pypi.org/project/PyMatting/
- Nuke Roto feather and per-shape motion blur: https://learn.foundry.com/nuke/content/reference_guide/draw_nodes/roto.html and https://learn.foundry.com/nuke/8.0/content/user_guide/rotopaint/adding_motionblur.html

**Unverified items, collected:** speed of a band-only closed-form solve at UHD; SAM2Matting running on torch 2.10 and accepting masks on frames other than the first; MatAnyone 2 weights license (no tag; S-Lab presumed); the Adobe DIM agreement text; VideoMaMa and GVM VRAM (third-party figures); UniVidX speed and VideoMatte240K terms; SD 2 base license for SDMatte; spconv and onnxruntime on sm_120; CorridorKey temporal behaviour; whether a matte counts as "content" under LTX AUP item 5.
