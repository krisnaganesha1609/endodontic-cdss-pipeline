"""Uji tanpa GPU dan tanpa data asli: python test_tahap1.py <path 03_radiomic_bridge.py>"""
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

rb = importlib.import_module("05_roi_bridge")
calibrate = importlib.import_module("03_calibrate")

script03 = Path(sys.argv[1]).resolve()
cwd = os.getcwd()
os.chdir(tempfile.mkdtemp())  # skrip 03 membuat folder processed/ saat diimpor
spec = importlib.util.spec_from_file_location("s03", script03)
s03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s03)
os.chdir(cwd)

rng = np.random.default_rng(0)
THR = {k: {"p05": .02, "p33": .05, "p66": .08, "p95": .25} for k in ("relative_area_pct", "cnr_score", "edge_gradient_raw")}
THR["cnr_score"] = {"p05": .26, "p33": .74, "p66": 1.16, "p95": 1.96}
THR["edge_gradient_raw"] = {"p05": 37, "p33": 54, "p66": 69, "p95": 110}
THR["circularity_score"] = {"median": .65}
CAL = {"classes": {c: {"method": "platt", "a": 1.0, "b": 0.0, "tier_high": .8, "tier_medium": .5}
                   for c in ("periapical_lesion", "caries", "restoration")},
       "region": {"upper_max": .45, "lower_min": .55}}


def test_sama_dengan_skrip_03():
    for _ in range(300):
        h, w = rng.integers(40, 400, 2)
        g = rng.integers(0, 256, (h, w), dtype=np.uint8)
        g = rb.cv2.GaussianBlur(g, (0, 0), 2)
        box = (*rng.uniform(0, 1, 2), *rng.uniform(.01, .9, 2))
        a, b = s03.yolo_to_xyxy(*box, w, h), rb.yolo_to_xyxy(*box, w, h)
        assert a == b
        ra, r = s03.extract_raw_radiomics(g, *a), rb.extract_raw_radiomics(g, *a)
        assert ra == r and s03.label_features(ra, THR) == rb.label_features(r, THR)


def test_json_dan_lean():
    g = rng.integers(60, 200, (300, 600), dtype=np.uint8)
    dets = [("Lesion_Periapical", .02, .7, .06, .1, .6), ("Caries", .5, .3, .05, .05, .9), ("Restoration", .06, .7, .05, .1, .4)]
    full = rb.build_full_json(g, dets, "periapical_2d", "x", THR, CAL)
    assert full == rb.build_full_json(g, dets[::-1], "periapical_2d", "x", THR, CAL)  # deterministik
    assert [f["class"] for f in full["findings"]] == ["caries", "periapical_lesion", "restoration"]
    assert [f["confidence_tier"] for f in full["findings"]] == ["high", "medium", "low_borderline"]
    assert set(full["findings"][1]["roi_quality"]) >= {"ring_clipped", "ring_overlaps_other_finding"}
    lean = rb.to_llm_payload(full)
    assert lean == s03.to_llm_payload(full)
    assert set(lean["findings"][1]) == {"finding_id", "class", "confidence_tier", "size",
                                        "radiolucency_contrast", "border_sharpness", "shape_regularity"}
    empty = rb.build_full_json(g, [], "panoramic_2d", "x", THR, CAL)
    assert empty["findings"] == [] and rb.to_llm_payload(empty)["total_findings"] == 0


def test_area_ragu():
    g = rng.integers(60, 200, (300, 600), dtype=np.uint8)
    cal = {"classes": {**CAL["classes"], "caries": {**CAL["classes"]["caries"], "display_min_prob": .3}}}
    # Platt a=1, b=0: peluang = skor. Karies 0,2 tersembunyi (batas 0,3) walau skornya di atas lesi 0,12.
    dets = [("Lesion_Periapical", .3, .7, .06, .1, .17), ("Lesion_Periapical", .7, .7, .06, .1, .06),
            ("Caries", .5, .3, .05, .05, .2), ("Restoration", .6, .4, .05, .1, .9)]
    full = rb.build_full_json(g, dets, "periapical_2d", "x", THR, cal)
    assert [(f["finding_id"], f["confidence"], f["shown_by_default"]) for f in full["findings"]] == [
        ("F1", .9, True), ("F2", .17, True), ("F3", .2, False), ("F4", .06, False)]
    assert full["hidden_findings"] == 2
    lean = rb.to_llm_payload(rb.default_view(full))
    assert [f["finding_id"] for f in lean["findings"]] == ["F1", "F2"] and lean["total_findings"] == 2
    assert set(lean) == set(s03.to_llm_payload(full)) and "shown_by_default" not in lean["findings"][0]
    assert full["total_findings"] == 4  # default_view tidak mengubah Full JSON


def test_region():
    assert rb.region_hint("periapical_2d", .1, .1, CAL["region"]) is None
    assert rb.region_hint("panoramic_2d", .1, .2, CAL["region"]) == {"jaw": "upper", "side": "image_left"}
    assert rb.region_hint("panoramic_2d", .5, .5, CAL["region"]) == {"jaw": "uncertain", "side": "midline"}
    d = Path(tempfile.mkdtemp())
    for i, y in enumerate(np.r_[rng.normal(.4, .03, 300), rng.normal(.65, .03, 300)]):
        (d / f"{i}.txt").write_text(f"0 0.5 {y:.4f} 0.02 0.02")
    r = calibrate.fit_region(d)
    assert .42 < r["upper_max"] < r["lower_min"] < .63, r


def test_kalibrasi():
    s = rng.uniform(.01, .99, 4000)
    y = (rng.uniform(size=4000) < s ** 2).astype(int)  # terlalu percaya diri
    for method in ("platt", "isotonic"):
        c = calibrate.fit(s, y, method)
        s2 = rng.uniform(.01, .99, 4000)
        y2 = (rng.uniform(size=4000) < s2 ** 2).astype(int)
        after = calibrate.d_ece([rb.calibrate_score(q, c) for q in s2], y2)
        assert after < .05 < calibrate.d_ece(s2, y2), (method, after)


def test_pencocokan_dan_titik_kerja():
    g = [(0, 0, 1, 1)]
    assert calibrate.match([((0, 0, 1, 1), .5), ((0, 0, 1, .9), .9)], g) == [(.9, 1), (.5, 0)]  # duplikat = salah
    op = calibrate.operating_point([.9, .8, .7, .6], [1, 0, 1, 0], 2, 2, .5)
    assert op == {"conf_min": .7, "val_sensitivity": 1.0, "val_fp_per_image": .5}


def test_ambang_ditolak_bila_terbalik():
    import json
    p = Path(tempfile.mkdtemp()) / "t.json"
    bad = json.loads(json.dumps(THR)); bad["cnr_score"]["p33"] = 9
    p.write_text(json.dumps(bad))
    try:
        rb.load_thresholds(p)
    except ValueError:
        return
    raise AssertionError("ambang rusak diterima")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("LULUS", k)
