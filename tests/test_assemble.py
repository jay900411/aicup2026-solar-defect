"""跨模態成因規則的單元測試（不需資料）。執行：python tests/test_assemble.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.assemble import assemble
from spkit.text.reason_rules import ALL_CATS

SENT = {c: "S_" + c for c in ALL_CATS}
SQ = [[0, 0], [10, 0], [10, 10], [0, 10]]


def pcat(**kw):
    v = [0.0] * len(ALL_CATS)
    for k, x in kw.items():
        v[ALL_CATS.index(k)] = x
    return v


def test_rule():
    det_eo = {"test/EO/image/f1.jpg": [{"points": SQ}], "test/EO/image/f2.jpg": [{"points": SQ}], "test/EO/image/f3.jpg": [{"points": SQ}]}
    det_ir = {"test/IR/image/f1.jpg": [{"points": SQ}], "test/IR/image/f2.jpg": [{"points": SQ}], "test/IR/image/f3.jpg": [{"points": SQ}]}
    cls_eo = {"test/EO/image/f1.jpg": [{"obj": 0, "p_cls": [0.1, 0, 0.9], "p_cat": pcat(crack_surface=0.9, crack_deep=0.1)}],
              "test/EO/image/f2.jpg": [{"obj": 0, "p_cls": [0.1, 0, 0.9], "p_cat": pcat(crack_deep=0.9)}],
              "test/EO/image/f3.jpg": [{"obj": 0, "p_cls": [0.9, 0, 0.1], "p_cat": pcat()}]}
    cls_ir = {"test/IR/image/f1.jpg": [{"obj": 0, "p_cls": [0.1, 0.9, 0], "p_cat": pcat(hot_hidden_electrical=0.8, hot_panel_broken=0.1, hot_cell_crack=0.05)}],
              "test/IR/image/f2.jpg": [{"obj": 0, "p_cls": [0.9, 0.1, 0], "p_cat": pcat()}],
              "test/IR/image/f3.jpg": [{"obj": 0, "p_cls": [0.1, 0.9, 0], "p_cat": pcat(hot_panel_broken=0.7, hot_diode_string=0.2)}]}
    out = assemble(det_eo, cls_eo, det_ir, cls_ir, SENT, 0.5, 0.5, "rule")
    # f1：EO 裂縫＋IR 熱點 → crack_deep（即使頭說 surface）；熱點在 {panel_broken, cell_crack} 中選 → panel_broken（頭說 hidden 被排除）
    assert out["test/EO/image/f1.jpg"][0]["reason"] == "S_crack_deep"
    assert out["test/IR/image/f1.jpg"][0]["reason"] == "S_hot_panel_broken"
    # f2：EO 裂縫、IR 無熱點 → crack_surface（即使頭說 deep）
    assert out["test/EO/image/f2.jpg"][0]["reason"] == "S_crack_surface"
    assert out["test/IR/image/f2.jpg"][0]["label"] == "solar_panel"
    # f3：IR 熱點、EO 無裂縫 → 在 {hidden, diode} 中選 → diode（頭說 panel_broken 被排除）
    assert out["test/IR/image/f3.jpg"][0]["reason"] == "S_hot_diode_string"
    head = assemble(det_eo, cls_eo, det_ir, cls_ir, SENT, 0.5, 0.5, "head")
    assert head["test/EO/image/f1.jpg"][0]["reason"] == "S_crack_surface"
    assert head["test/IR/image/f1.jpg"][0]["reason"] == "S_hot_hidden_electrical"
    # 只有單一模態 → 退回 head
    only_ir = assemble(None, None, det_ir, cls_ir, SENT, 0.5, 0.5, "rule")
    assert only_ir["test/IR/image/f1.jpg"][0]["reason"] == "S_hot_hidden_electrical"


def test_rule_source():
    """熱點輸出混入低精確候選（relhot 把 p 設成 1.0）時，裂縫成因規則改看 CNN 本身的機率。"""
    det_eo = {"test/EO/image/f1.jpg": [{"points": SQ}]}
    det_ir = {"test/IR/image/f1.jpg": [{"points": SQ}]}
    cls_eo = {"test/EO/image/f1.jpg": [{"obj": 0, "p_cls": [0.1, 0, 0.9], "p_cat": pcat()}]}
    merged = {"test/IR/image/f1.jpg": [{"obj": 0, "p_cls": [0.0, 1.0, 0], "p_cat": pcat(hot_hidden_electrical=0.9)}]}
    cnn = {"test/IR/image/f1.jpg": [{"obj": 0, "p_cls": [0.8, 0.2, 0], "p_cat": pcat(hot_hidden_electrical=0.9)}]}
    a = assemble(det_eo, cls_eo, det_ir, merged, SENT, 0.1, 0.5, "rule")
    assert a["test/EO/image/f1.jpg"][0]["reason"] == "S_crack_deep" and a["test/IR/image/f1.jpg"][0]["label"] == "hotspot"
    b = assemble(det_eo, cls_eo, det_ir, merged, SENT, 0.1, 0.5, "rule", rule_cls_ir=cnn, rule_thr_hot=0.5)
    assert b["test/EO/image/f1.jpg"][0]["reason"] == "S_crack_surface"   # 規則只看 CNN 0.2 < 0.5 → 無高信心熱點 → 表層
    assert b["test/IR/image/f1.jpg"][0]["label"] == "hotspot"             # 熱點輸出本身不變
    c = assemble(det_eo, cls_eo, det_ir, merged, SENT, 0.1, 0.5, "rule", rule_cls_ir=None, rule_thr_hot=None)
    assert c == a                                                          # 不給參數＝原行為


def test_shape_rule():
    """沒有 EO 裂縫時，形狀規則取代成因頭；有 EO 裂縫時不受影響。"""
    det_eo = {"test/EO/image/f1.jpg": [{"points": SQ}], "test/EO/image/f2.jpg": [{"points": SQ}]}
    det_ir = {"test/IR/image/f1.jpg": [{"points": SQ}, {"points": SQ}], "test/IR/image/f2.jpg": [{"points": SQ}]}
    cls_eo = {"test/EO/image/f1.jpg": [{"obj": 0, "p_cls": [0.9, 0, 0.1], "p_cat": pcat()}],
              "test/EO/image/f2.jpg": [{"obj": 0, "p_cls": [0.1, 0, 0.9], "p_cat": pcat()}]}
    head_says_diode = pcat(hot_diode_string=0.9, hot_hidden_electrical=0.1, hot_panel_broken=0.8)
    cls_ir = {"test/IR/image/f1.jpg": [{"obj": 0, "p_cls": [0.1, 0.9, 0], "p_cat": head_says_diode}, {"obj": 1, "p_cls": [0.1, 0.9, 0], "p_cat": head_says_diode}],
              "test/IR/image/f2.jpg": [{"obj": 0, "p_cls": [0.1, 0.9, 0], "p_cat": head_says_diode}]}
    band = {"test/IR/image/f1.jpg": {0: 1.1, 1: 4.2}, "test/IR/image/f2.jpg": {0: 1.1}}
    out = assemble(det_eo, cls_eo, det_ir, cls_ir, SENT, 0.5, 0.5, "rule", hot_band=band, diode_band_thr=2.5)
    assert out["test/IR/image/f1.jpg"][0]["reason"] == "S_hot_hidden_electrical"   # 局部 → 隱裂（成因頭說二極體被覆寫）
    assert out["test/IR/image/f1.jpg"][1]["reason"] == "S_hot_diode_string"        # 條帶 → 二極體
    assert out["test/IR/image/f2.jpg"][0]["reason"] == "S_hot_panel_broken"        # 有 EO 裂縫 → 規則不介入，照原本 {panel_broken, cell_crack}
    base = assemble(det_eo, cls_eo, det_ir, cls_ir, SENT, 0.5, 0.5, "rule")
    assert base["test/IR/image/f1.jpg"][0]["reason"] == "S_hot_diode_string"      # 不給 hot_band＝原行為


if __name__ == "__main__":
    test_rule()
    test_rule_source()
    test_shape_rule()
    print("assemble tests passed")
