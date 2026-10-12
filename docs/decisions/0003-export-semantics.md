# 0003: Export details the PRD leaves open (PRD 10.1, 10.2)

Date: 2026-10-12. Status: adopted for Phase A. Item 5 deviates from the PRD wording, approved by the user for Nuke compatibility.

1. **Holdout formula.** "A minus B" (FR-LAY-04) is `A * (1 - B)`, using B's own coverage before layer order: Nuke's stencil. It equals subtraction on hard edges and stays in 0..1 on soft ones.
2. **Layer order.** Front to back, each object is multiplied by what the objects in front leave uncovered (`remaining *= 1 - c`), so Cryptomatte coverage sums to at most 1. Objects missing from `layer_order` go to the back.
3. **Alpha gets holdouts, not layer order.** PRD 10.2 lists holdouts only, so each alpha is the object's whole matte minus its holdouts. Cryptomatte gets both.
4. **Coverage source default is (b) cleaned mask until logits exist.** The PRD default (a) needs the adapter to store logits (B3, plus the `zstandard` dependency question). The mask path is the stage 1 upscale (nearest, then a 1 px Gaussian) plus `cleanup`, the same masks the spline pipeline uses. Switch the default to (a) in B3.
5. **Manifest hash (deviates from the PRD wording, for Nuke).** PRD 10.1 says "raw 8-digit hex hash", as Blender writes. Psyop's Nuke gizmo (`CryptomatteInfo.parse_manifest`) reinterprets manifest hex bits directly as the pixel float with no exponent fix, so a raw hash would not match the pixels for the about 2 in 256 names that need the fix. The user chose Nuke and Silhouette compatibility over Blender's convention (2026-10-12), so the manifest stores the hex of the stored float's bits, which equals the raw hash for every other name. `tools/decode_crypto.py` reads the manifest exactly as Nuke does. Still check one fixed-exponent name in Nuke's gizmo during B6.
6. **Not yet enforced:** "names frozen once exported" needs a project.json field (schema bump + migration). Export currently requires unique names only. Do this with the UI (A11), where renames happen.
