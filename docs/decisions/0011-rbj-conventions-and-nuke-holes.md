# 0011: `.rbj` pixel convention, Nuke `.nk` output, linear keys, and holes in Nuke (A10)

Date: 2026-10-14. Status: **accepted** for items 1, 2, 3 (option A) and 5 (project owner, 2026-10-14: "Should write to nuke format and .rbj", then ".nk script" and "Roto node per object"); item 4 open. Items 3 and 5 change PRD 10.4, FR-EXP-04, PRD 13 (no Nuke install task) and PRD 14 (Nuke round trip on the `.nk`). Evidence: host research in session 11 (rotobot-nuke 0.4.0 and Tokgan's Silhouette importer, both MIT; the Foundry and Boris FX scripting docs; Nuke 17.1 measurements published in `github.com/shango/rotobridge`, `test/golden/nuke_probe/17.1v1/` and `prd.md` section 18). Nuke and Silhouette are not installed on this box, so nothing here has been run in a host yet; B6 verifies it.

## 1. Pixel convention of `.rbj` coordinates (built)

PRD 10.3 says "plate pixels, origin top-left, y down" without saying whether a whole number is a pixel's centre or its corner. Inside the app, splines come from mask arrays, so pixel `i` is centred on `i` (its area is `i - 0.5` to `i + 0.5`); `splines.bezier.rasterize` uses the same rule. Nuke (origin at the lower-left corner of the image) and Silhouette (world edge at the image edge) both measure from the image corner, where pixel `i` is centred on `i + 0.5`.

**Decision:** `.rbj` coordinates are measured from the top-left **corner** of the plate: the plate covers `0..width` by `0..height`, and pixel `(i, j)` is centred on `(i + 0.5, j + 0.5)`. The writer adds 0.5 to every coordinate (points and handles) of the internal splines. Importers then only flip y (Nuke: `height - y`) or apply Silhouette's documented world transform, with no half-pixel terms. Without this every imported shape would sit half a pixel up and left of the matte. Written into the schema description and PRD 10.3; locked by the host round-trip tests (B6), which compare the host's render with the app's raster.

## 2. Linear key interpolation in Nuke (built in the `.nk` writer)

Key reduction (PRD 9 stage 6) keeps only the keys a host needs when it interpolates **linearly** between them. Nuke interpolates a new roto key cubically by default, so in-between frames would drift from the solved shapes. Measured on Nuke 17.1: the control is per key, `AnimCurveKey.interpolationType = nuke.rotopaint.InterpolationType.eLinearInterpolationType + 1`; the curve type is the spline basis, not the interpolation. In the serialised form this is the key's interpolation field, written as `2` on every key of every point's centre and both tangents (the field Nuke serialises defaults to 256, the same unset value the Python field reports, which behaves cubic). Silhouette's scripted path keys: interpolation is not documented; B6 checks it in the host (the `.fxs` format stores `interp="linear"`, so linear exists).

## 3. Holes in Nuke (accepted: option A)

PRD 10.4 asks for one Roto node with one layer per object, and the `.rbj` marks holes `"mode": "subtract"`. Nuke's roto has no boolean subtract (measured on 17.1):

- The blend mode `minus` (`bm` 12) cuts a hole only into what is drawn **below** it, and it cuts **everything** below it in the node, including other objects' layers (layers have no blend mode of their own).
- Where the hole shape reaches past its outer shape, alpha goes to **-1**.

So in a single Roto node, a hole in a front object (for example the gap between a person's arm and body) would also erase any object behind it seen through the gap.

Options:

- **A (recommended): one Roto node per object.** Each node is named after its object and holds only that object's shapes, each hole drawn directly above its outer shape, followed by a Clamp node (0 to 1) so a hole that pokes past its outline cannot make negative alpha. Objects never cut each other. The importer puts the nodes side by side with a Merge (max) of all of them for a combined matte. Artists get one roto per object, which is also how per-object alpha is delivered (PRD 10.2).
- **B: one Roto node, a layer per object, as PRD 10.4 says.** Holes use `minus` above their outer shape; a hole also erases objects behind it, and a Clamp follows the node. Simple, but wrong wherever objects overlap.
- **C: one Roto node; objects with holes get their own node.** Mixed layout; harder to explain.

Silhouette has a real `Subtract` blend mode ("subtracts the object from other objects") and blend modes on layers, so the Silhouette action keeps PRD 10.5's layout (one Roto node, a layer per object, holes as Subtract). Whether its subtract stays inside the layer is unverified until B6; if it does not, the same per-object choice applies there.

## 4. RotoBridge's `.rbj` (needs the owner)

PRD 16 asks whether a RotoBridge `.rbj` spec exists. It does: `github.com/shango/rotobridge`, `spec/rbj-v1.md` (frozen 2026-08-20), a different format with the same extension: Nuke space (bottom-left, y up), vertex-relative handles, dense per-frame data with optional sparse keys, opacity and feather per frame, no layers, colours or lifetime, and `union` / `difference` / `intersection` shapes of which only `union` reaches Nuke. PRD 10.3 says an adapter maps one to the other and this app's schema stays the contract. The repo has no LICENSE file, so no RotoBridge code is used here without the owner's word; only its published measurements are cited.

## 5. Nuke gets a `.nk` script instead of an in-Nuke importer (accepted)

The owner asked for the app to write Nuke's own format as well as the `.rbj`. The app writes `{shot}.nk` from the validated `.rbj`: one Roto node per object (item 3), a Clamp each and a Merge (max), ready to open, import or paste in Nuke 15+. Nothing is installed in Nuke, so the in-Nuke Python importer of PRD 10.4 and the installer's `menu.py` task (PRD 13) are dropped. The `.rbj` stays the app's contract and feeds the Silhouette action (PRD 10.5) and any other tool.

The `.nk` follows the NDK Roto serialisation grammar, using Nuke's own written form where the grammar is ambiguous (control points as left tangent, centre, right tangent; tangent-relative curve flag 8192; renderable shape flag 512; Root layer flag 2097152), all taken from Nuke 17.1 output published by RotoBridge. Animated curves use the grammar's explicit key form (time, value, both tangents, interpolation on every key) rather than the compact shared-times form. Unverified until B6 runs `nuke -t`: the frame-range lifetime value (`ltt` 4, from the order of the Lifetime menu), the feather curve written as `idem`, in handle to left tangent, and loading in Nuke 15 and 16.

## Artist-facing impact

Imported shapes sit exactly on the matte (item 1) and move exactly as solved between keys (item 2). In Nuke the artist opens one `.nk`: one Roto node per object, editable on their own, with holes that never cut another object.
