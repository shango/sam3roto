"""PRD 10 exports: per-object alpha (FR-EXP-02), shot export, manifest (FR-EXP-01/06/07),
coverage sources (PRD 10.1: logits, mask, splines)."""

import json
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import pytest
from decode_crypto import decode
from make_synthetic import ShotSpec, make_shot, write_shot

from sam3roto.cli import create_project
from sam3roto.cli import main as cli_main
from sam3roto.core.project import Project
from sam3roto.export.alpha import write_alpha
from sam3roto.export.cryptomatte import resolve_layers
from sam3roto.export.shot import ExportSettings, export_shot
from sam3roto.splines import storage
from sam3roto.splines.bezier import rasterize
from sam3roto.splines.cleanup import cleanup, upscale
from sam3roto.splines.pipeline import SolvedShape
from sam3roto.store import logits as lg
from sam3roto.store.masks import MaskStore

W, H, FRAMES = 160, 100, 3


def _read(path: Path) -> tuple[oiio.ImageSpec, np.ndarray]:
    inp = oiio.ImageInput.open(str(path))
    spec = inp.spec()
    px = np.asarray(inp.read_image(0, 0, 0, spec.nchannels, "float"))
    inp.close()
    return spec, px.reshape(spec.height, spec.width, spec.nchannels)


def _disc(cx: float, cy: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[:H, :W]
    return np.hypot(xx - cx, yy - cy) <= r


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """car (front) overlaps person; person holds out tree; tree has no mask on frame 1002."""
    shot = tmp_path_factory.mktemp("plate")
    pattern = write_shot(make_shot(ShotSpec(frames=FRAMES, width=W, height=H, radius=20)), shot)
    folder = tmp_path_factory.mktemp("proj") / "sh010.s3r"
    proj = create_project(str(pattern), folder)
    car, person, tree = (proj.add_object(n) for n in ("car", "person", "tree"))
    person.holdouts = [tree.id]
    proj.layer_order = [car.id, person.id, tree.id]
    proj.save(folder)
    store = MaskStore(folder / "masks.sqlite")
    job = store.start_job("propagate")
    for f in range(proj.plate.first, proj.plate.last + 1):
        dx = 3 * (f - proj.plate.first)
        masks = {car.id: _disc(60 + dx, 50, 25), person.id: _disc(85 + dx, 50, 25)}
        if f != proj.plate.first + 1:
            masks[tree.id] = _disc(110, 40, 20)
        store.put_frame(f, masks, "propagate", job)
    store.put_frame(proj.plate.first, {car.id: _disc(62, 50, 25)}, "prompt", job)  # v2
    store.finish_job(job, "ok")
    store.close()
    return folder


def test_alpha_is_half_channel_a_with_plate_windows(tmp_path: Path) -> None:
    """FR-EXP-02: single channel A, HALF, ZIP, data and display windows preserved."""
    cov = np.linspace(0, 1, 40 * 30, dtype=np.float32).reshape(30, 40)
    path = tmp_path / "a.1001.exr"
    write_alpha(path, cov, (4, 5, 43, 34), (0, 0, 49, 39), pixel_aspect=2.0)
    spec, px = _read(path)
    assert spec.channelnames == ("A",)
    assert str(spec.format) == "half"
    assert spec.get_string_attribute("compression") == "zip"
    assert (spec.x, spec.y, spec.width, spec.height) == (4, 5, 40, 30)
    assert (spec.full_x, spec.full_y, spec.full_width, spec.full_height) == (0, 0, 50, 40)
    assert spec.get_float_attribute("PixelAspectRatio") == 2.0
    np.testing.assert_allclose(px[..., 0], cov, atol=1e-3)


def test_shot_export_mask_coverage(project: Path, tmp_path: Path) -> None:
    """FR-EXP-01/02/06: crypto decodes to the layer-resolved alphas; holdouts in both."""
    out = tmp_path / "exports"
    manifest_path = export_shot(project, ExportSettings(out_dir=out, coverage="mask"))
    proj = Project.load(project)
    names = {o.id: o.name for o in proj.objects}
    first, last = proj.plate.first, proj.plate.last
    for f in range(first, last + 1):
        alphas = {}
        for oid, name in names.items():
            _, px = _read(out / f"sh010_{name}.{f:04d}.exr")
            alphas[oid] = px[..., 0]
        assert alphas[next(o for o in names if names[o] == "tree")].max() == (
            0.0 if f == first + 1 else 1.0
        )
        mattes = decode(out / f"sh010_CryptoObject.{f:04d}.exr")
        resolved = resolve_layers(alphas, proj.layer_order)
        for oid, name in names.items():
            # Alpha is HALF, so compare at half precision.
            np.testing.assert_allclose(mattes[name], resolved[oid], atol=2e-3)
        car, person = (mattes[n] for n in ("car", "person"))
        assert ((car > 0.5) & (person > 0.5)).sum() == 0  # car is in front
    # Person minus tree: no person coverage inside the tree on frame `first`.
    person_a = _read(out / f"sh010_person.{first:04d}.exr")[1][..., 0]
    tree_m = _disc(110, 40, 15)
    assert person_a[tree_m].max() < 0.01

    m = json.loads(manifest_path.read_text())
    assert m["export_manifest_version"] == 2
    assert m["files"]["rbj"] is None  # no object has splines
    assert m["coverage_source"] == "mask"
    assert m["frames"] == [first, last]
    assert m["app_version"] == proj.app_version and m["model"] == proj.model
    assert len(m["transform_hash"]) == 40
    by_name = {o["name"]: o for o in m["objects"]}
    assert by_name["car"]["mask_versions"][str(first)] == 2
    assert str(first + 1) not in by_name["tree"]["mask_versions"]
    assert by_name["person"]["holdouts"] == [by_name["tree"]["id"]]
    assert m["layer_order"] == proj.layer_order


def test_shot_export_logits_coverage(project: Path, tmp_path: Path) -> None:
    """PRD 10.1 coverage source (a), the default: sigmoid of the upsampled logits; frames
    stored without logits fall back to the cleaned mask (decision 0003 item 4)."""
    folder = tmp_path / "sh030.s3r"
    proj = Project.load(project)
    proj.objects = proj.objects[:1]
    proj.layer_order = [proj.objects[0].id]
    proj.save(folder)
    car = proj.objects[0].id
    first = proj.plate.first
    yy, xx = np.mgrid[:16, :16]
    logits = (6.0 - np.hypot(xx - 6.5, yy - 7.5)) * 2.0  # a soft disc, 16x16 like SAM's 288
    store = MaskStore(folder / "masks.sqlite")
    job = store.start_job("propagate")
    disc = lg.to_mask(logits, H, W)
    store.put_frame(first, {car: disc}, "propagate", job, None, {car: logits})
    store.put_frame(first + 1, {car: _disc(60, 50, 25)}, "propagate", job)
    store.close()
    st = ExportSettings(out_dir=tmp_path / "x", crypto=False, first=first, last=first + 1)
    assert st.coverage == "logits"
    m = json.loads(export_shot(folder, st).read_text())
    assert m["coverage_source"] == "logits"
    a0 = _read(tmp_path / "x" / f"sh030_car.{first:04d}.exr")[1][..., 0]
    np.testing.assert_allclose(a0, lg.coverage(logits, H, W), atol=1e-3)  # HALF
    assert 0.0 < a0.min() < 0.01 and a0.max() > 0.99 and ((a0 > 0.01) & (a0 < 0.99)).any()
    a1 = _read(tmp_path / "x" / f"sh030_car.{first + 1:04d}.exr")[1][..., 0]
    expected = cleanup(upscale(_disc(60, 50, 25), H, W))
    np.testing.assert_allclose(a1, expected, atol=1e-3)


def test_shot_export_frame_range_and_templates(project: Path, tmp_path: Path) -> None:
    """FR-EXP-07: frame range and naming tokens."""
    proj = Project.load(project)
    f = proj.plate.first + 1
    st = ExportSettings(
        out_dir=tmp_path,
        first=f,
        last=f,
        alpha=False,
        crypto_template="{shot}/{layer}_v1.{frame:05d}.exr",
    )
    export_shot(project, st)
    assert [p.relative_to(tmp_path).as_posix() for p in sorted(tmp_path.rglob("*.exr"))] == [
        f"sh010/CryptoObject_v1.{f:05d}.exr"
    ]


def test_shot_export_spline_coverage(project: Path, tmp_path: Path) -> None:
    """PRD 10.1 coverage source (c): rasterised splines, subtract shapes cut holes."""
    folder = tmp_path / "sh020.s3r"
    proj = Project.load(project)
    proj.objects = proj.objects[:1]
    proj.layer_order = [proj.objects[0].id]
    proj.save(folder)

    def square(x0: float, y0: float, s: float) -> np.ndarray:
        pts = np.array([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]], float)
        return np.concatenate([pts, pts, pts], axis=1)  # handles on the points: straight

    n = FRAMES
    outer = SolvedShape("o_s0", "add", 0, n - 1, 4, {0: square(20, 20, 60)}, [], {})
    hole = SolvedShape("o_s1", "subtract", 0, n - 1, 4, {0: square(40, 40, 20)}, [], {})
    storage.save(folder, proj.objects[0].id, [outer, hole], proj.plate.first)
    export_shot(folder, ExportSettings(out_dir=tmp_path / "x", coverage="splines", crypto=False))
    a = _read(tmp_path / "x" / f"sh020_car.{proj.plate.first:04d}.exr")[1][..., 0]
    assert a[30, 30] == 1.0 and a[50, 50] == 0.0 and a[10, 10] == 0.0
    expected = rasterize(square(20, 20, 60), H, W) * (1 - rasterize(square(40, 40, 20), H, W))
    np.testing.assert_allclose(a, expected, atol=1e-3)  # HALF


def test_export_rejects_duplicate_names(project: Path, tmp_path: Path) -> None:
    folder = tmp_path / "dup.s3r"
    proj = Project.load(project)
    proj.objects[1].name = proj.objects[0].name
    proj.save(folder)
    with pytest.raises(ValueError, match="unique"):
        export_shot(folder, ExportSettings(out_dir=tmp_path / "x"))


def test_cli_export(project: Path, tmp_path: Path) -> None:
    rc = cli_main(
        [
            "export",
            str(project),
            "--out",
            str(tmp_path),
            "--no-alpha",
            "--first",
            "1001",
            "--last",
            "1001",
        ]
    )
    assert rc == 0
    assert [p.name for p in sorted(tmp_path.iterdir())] == [
        "export_manifest.json",
        "sh010_CryptoObject.1001.exr",
    ]
