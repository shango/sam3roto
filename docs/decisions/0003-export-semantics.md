# 0003: Export details the PRD leaves open (PRD 10.1, 10.2)

Date: 2026-10-12. Status: adopted for Phase A; none of these deviate from the PRD text.

1. **Holdout formula.** "A minus B" (FR-LAY-04) is `A * (1 - B)`, using B's own coverage before layer order: Nuke's stencil. It equals subtraction on hard edges and stays in 0..1 on soft ones.
2. **Layer order.** Front to back, each object is multiplied by what the objects in front leave uncovered (`remaining *= 1 - c`), so Cryptomatte coverage sums to at most 1. Objects missing from `layer_order` go to the back.
3. **Alpha gets holdouts, not layer order.** PRD 10.2 lists holdouts only, so each alpha is the object's whole matte minus its holdouts. Cryptomatte gets both.
4. **Coverage source default is (b) cleaned mask until logits exist.** The PRD default (a) needs the adapter to store logits (B3, plus the `zstandard` dependency question). The mask path is the stage 1 upscale (nearest, then a 1 px Gaussian) plus `cleanup`, the same masks the spline pipeline uses. Switch the default to (a) in B3.
5. **Manifest hash.** The manifest stores each name's raw MurmurHash3 hex, as the PRD and Blender do. Pixels store the exponent-fixed float. The decoder applies the same fix to manifest values. About 2 in 256 names hit the fix; check one in Nuke's gizmo during B6.
6. **Not yet enforced:** "names frozen once exported" needs a project.json field (schema bump + migration). Export currently requires unique names only. Do this with the UI (A11), where renames happen.
