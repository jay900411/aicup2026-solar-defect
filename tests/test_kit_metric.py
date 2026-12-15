"""用 kit README 第 5、7 節的算例驗證本地實作。執行：python tests/test_kit_metric.py"""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.eval.kit_metric import evaluate, ClassAccum, localization_image, match_image, text_score


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def obj(label, points, **kw):
    d = {"label": label, "points": points}
    d.update(kw)
    return d


def test_section5_example():
    gts = [obj("crack", rect(0, 0, 10, 10)), obj("crack", rect(20, 0, 30, 10))]
    preds = [obj("crack", rect(0, 0, 10, 8)), obj("crack", rect(0, 0, 10, 5)), obj("crack", rect(5, 0, 30, 10))]
    acc = ClassAccum()
    localization_image(gts, preds, "crack", acc)
    assert math.isclose(acc.r_sum, 0.64 + 0.4, abs_tol=1e-9), acc
    assert math.isclose(acc.s_sum, 0.8 + 0 + 0.32, abs_tol=1e-9), acc
    assert math.isclose(acc.f1(), 0.4346, abs_tol=5e-4), acc.f1()
    collinear = [(0, 0), (1, 1), (2, 2)]
    acc2 = ClassAccum()
    localization_image(gts, preds + [obj("crack", collinear)], "crack", acc2)
    assert acc2.n_pred == 4 and math.isclose(acc2.f1(), 0.364, abs_tol=5e-4), acc2.f1()
    two_point = [(0, 0), (10, 8)]
    acc3 = ClassAccum()
    localization_image(gts, [obj("crack", two_point)], "crack", acc3)
    assert math.isclose(acc3.r_sum, 0.64, abs_tol=1e-9)


def test_macro_average_and_listing():
    gt = {"a": [obj("solar_panel", rect(0, 0, 10, 10))]}
    pred = {"a": [obj("solar_panel", rect(0, 0, 10, 10)), obj("hotspot", rect(50, 50, 60, 60))]}
    r = evaluate(gt, pred)
    assert math.isclose(r.f1_tiou, 0.5, abs_tol=1e-9), r.per_class


def test_matching_greedy():
    gts = [obj("hotspot", rect(0, 0, 10, 10)), obj("hotspot", rect(10, 0, 20, 10))]
    preds = [obj("hotspot", rect(0, 0, 20, 10)), obj("hotspot", rect(1, 0, 10, 10))]
    m = [(a, b, round(c, 6)) for a, b, c in match_image(gts, preds, "hotspot")]
    assert (0, 1, 0.9) in m, m
    assert any(a == 1 and b == 0 for a, b, _ in m), m


def fake_scorer(cands, refs):
    return [float(c[1:]) for c in cands]


def category_of(key, g):
    return g["cat"]


def test_section7_example():
    gt = {"img": [
        obj("hotspot", rect(0, 0, 10, 10), cat="A"), obj("hotspot", rect(20, 0, 30, 10), cat="A"),
        obj("hotspot", rect(40, 0, 50, 10), cat="A"), obj("hotspot", rect(60, 0, 70, 10), cat="A"),
        obj("hotspot", rect(0, 20, 10, 30), cat="B"), obj("hotspot", rect(20, 20, 30, 30), cat="B"),
    ]}
    fullwidth_space = chr(0x3000)
    base = [obj("hotspot", rect(0, 0, 10, 10), reason="s0.80"), obj("hotspot", rect(20, 0, 30, 10), reason="s0.60"),
            obj("hotspot", rect(40, 0, 50, 10), reason=fullwidth_space), obj("hotspot", rect(60, 0, 63, 10), reason="s0.99")]
    refs = {"A": ["x"], "B": ["y"]}
    pred = {"img": base + [obj("hotspot", rect(0, 20, 10, 30), reason="s0.70"), obj("hotspot", rect(20, 20, 30, 30), reason="s0.50"),
                           obj("hotspot", rect(90, 90, 99, 99), reason="s0.10")]}
    f1, d = text_score(gt, pred, ["img"], category_of, refs, fake_scorer)
    assert math.isclose(d["raw"], 0.525, abs_tol=1e-6) and math.isclose(f1, 0.5625, abs_tol=1e-6), d
    pred2 = {"img": base + [obj("hotspot", rect(0, 20, 3, 30), reason="s0.7")]}
    assert text_score(gt, pred2, ["img"], category_of, refs, fake_scorer)[0] == 0.0
    pred3 = {"img": base + [obj("hotspot", rect(0, 20, 10, 30), reason="s0.10"), obj("hotspot", rect(20, 20, 30, 30), reason="s-0.20")]}
    assert text_score(gt, pred3, ["img"], category_of, refs, fake_scorer)[0] == 0.0
    pred4 = {"img": base + [obj("hotspot", rect(0, 20, 10, 30), reason="s0.20"), obj("hotspot", rect(20, 20, 30, 30), reason="s0.20")]}
    f4, d4 = text_score(gt, pred4, ["img"], category_of, refs, fake_scorer)
    assert math.isclose(d4["raw"], 0.28, abs_tol=1e-6) and f4 == 0.0, d4


if __name__ == "__main__":
    test_section5_example()
    test_macro_average_and_listing()
    test_matching_greedy()
    test_section7_example()
    print("all kit metric tests passed")
