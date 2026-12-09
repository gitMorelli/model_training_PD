"""
Sanity tests for src/utils/handwriting_features on synthetic grids with
known properties.  Run:  python -m pytest src/tests/test_handwriting_features.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.handwriting_features import (FEATURES, extract_image_properties,  # noqa: E402
                                            list_features, output_columns,
                                            run_extraction)
from src.utils.handwriting_features.synthetic import make_grid, scenario  # noqa: E402


def _cells(res, key):
    return np.array([d[key] for d in res.per_cell])


# --------------------------------------------------------------------------- #
# schema / plumbing
# --------------------------------------------------------------------------- #
def test_every_feature_runs_without_error():
    img, xs, ys = scenario("shapes")
    res = run_extraction(img, xs, ys, strict=True)
    assert res.props["n_feature_errors"] == 0


def test_same_keys_for_empty_and_full_images():
    img, xs, ys = scenario("shapes")
    full = extract_image_properties(img, xs, ys)
    empty = extract_image_properties(Image.new("L", img.size, 0), xs, ys)
    assert list(full) == list(empty)
    assert all(isinstance(v, (bool, int, float)) for v in full.values())


def test_groups_partition_the_columns():
    cols = output_columns()
    generic = output_columns(groups=("generic",))
    pd_ = output_columns(groups=("pd",))
    assert set(generic) | set(pd_) == set(cols)
    assert not set(generic) & set(pd_)
    img, xs, ys = scenario("shapes")
    p = extract_image_properties(img, xs, ys, groups=("pd",))
    assert all(c in p for name in pd_ for c in pd_[name])
    assert not any(c in p for name in generic for c in generic[name])


def test_histograms_are_normalised():
    img, xs, ys = scenario("shapes")
    p = extract_image_properties(img, xs, ys)
    for f in FEATURES.values():
        if f.kind == "pooled" and f.pool == "pdf":
            s = sum(p[c] for c in output_columns(include=[f.name])[f.name])
            assert s == pytest.approx(1.0), f.name


def test_include_single_feature():
    img, xs, ys = scenario("shapes")
    p = extract_image_properties(img, xs, ys, include=["pd_pdad"], reductions=("mean",))
    assert "cell_pd_pdad_angle_mean_mean" in p
    assert not any(k.startswith("hist_") for k in p)


def test_list_features_has_both_groups():
    groups = {g for _, g, *_ in list_features()}
    assert groups == {"generic", "pd"}


# --------------------------------------------------------------------------- #
# ground truth on synthetic glyphs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shear", [-20, -10, 0, 10, 20])
def test_slant_estimators_recover_shear(shear):
    img, xs, ys = make_grid([dict(glyph="l", shear_deg=shear)] * 4, n_cols=4)
    res = run_extraction(img, xs, ys, families=("slant",), legacy_compat=False)
    for key in ("slant_deg", "slant_entropy_deg", "slant_contour_deg", "slant_cc_deg",
                "pd_seg_slant_mean"):
        assert np.nanmedian(_cells(res, key)) == pytest.approx(shear, abs=4), key


def test_legacy_slant_sign_is_inverted_in_compat_mode():
    img, xs, ys = make_grid([dict(glyph="l", shear_deg=20)] * 4, n_cols=4)
    res = run_extraction(img, xs, ys, include=["slant_shear"])
    assert np.nanmedian(_cells(res, "slant_deg")) < 0


def test_archedness_half_circle_and_loop_area():
    img, xs, ys = make_grid([dict(glyph="arch"), dict(glyph="cup"), dict(glyph="o")], n_cols=3)
    res = run_extraction(img, xs, ys, include=["pd_segment_shape", "pd_segment_size"])
    arch, cup, o = res.per_cell
    assert arch["pd_seg_archedness_mean"] == pytest.approx(0.40, abs=0.05)
    assert cup["pd_seg_archedness_mean"] == pytest.approx(-0.40, abs=0.05)
    assert o["pd_seg_loop_area_mean"] == pytest.approx(0.28, abs=0.03)


def test_tremor_features_increase_with_tremor():
    for glyph in ("o", "n", "X"):
        cells = [dict(glyph=glyph, tremor_amp=a, seed=1) for a in (0.0, 1.0)]
        img, xs, ys = make_grid(cells, n_cols=2)
        res = run_extraction(img, xs, ys, include=["pd_tremor_relative", "pd_tremor_deviation"])
        calm, shaky = res.per_cell
        for k in ("pd_cnt_rel_tremor_mean", "pd_cnt_dev_rms", "pd_skel_rel_tremor_mean"):
            assert shaky[k] > calm[k], (glyph, k)


def test_micrographia_trends():
    img, xs, ys = scenario("micrographia")
    p = extract_image_properties(img, xs, ys, include=["trends", "pd_profile_area_diff"])
    assert p["trend_bbox_height_slope_norm"] < 0
    assert p["trend_ink_area_slope_norm"] < 0
    assert abs(p["trend_stroke_width_mean_slope_norm"]) < 0.01
    assert p["pd_hpp_area_diff_mean"] > 0          # constant stroke width, smaller letters


def test_stroke_width_fixed_when_not_legacy():
    img, xs, ys = make_grid([dict(glyph="l")] * 2, n_cols=2, width=3)
    fixed = run_extraction(img, xs, ys, include=["stroke_width"], legacy_compat=False)
    assert np.median(_cells(fixed, "stroke_width_mean")) == pytest.approx(3.5, abs=1.0)


def test_topology_counts():
    img, xs, ys = make_grid([dict(glyph="o"), dict(glyph="X"), dict(glyph="l")], n_cols=3)
    res = run_extraction(img, xs, ys, include=["holes", "loops", "junctions"])
    o, x, l = res.per_cell
    assert o["n_holes"] == 1 and o["n_loops"] == 1
    assert x["n_holes"] == 0 and x["n_crossings"] >= 1
    assert l["n_endpoints"] == 2 and l["n_junctions"] == 0


def test_polarity_independent():
    img, xs, ys = scenario("shapes", ink_bright=True)
    inv = Image.fromarray(255 - np.asarray(img))
    a = extract_image_properties(img, xs, ys, include=["basic_size", "lbp_pdf", "pd_pdad"])
    b = extract_image_properties(inv, xs, ys, ink_is_bright=False,
                                 include=["basic_size", "lbp_pdf", "pd_pdad"])
    for k in a:
        assert a[k] == pytest.approx(b[k], nan_ok=True), k


@pytest.mark.parametrize("bright", [True, False])
def test_otsu_on_two_tone_images(bright):
    """threshold_otsu returns the darker value on a 0/255 image: the ink mask
    must still be the strokes, not the whole image."""
    img, xs, ys = scenario("shapes", ink_bright=bright)
    fixed = extract_image_properties(img, xs, ys, ink_is_bright=bright, include=["basic_size"])
    otsu = extract_image_properties(img, xs, ys, ink_is_bright=bright, use_otsu=True,
                                    include=["basic_size"])
    assert otsu["cell_ink_area_mean"] == pytest.approx(fixed["cell_ink_area_mean"])
