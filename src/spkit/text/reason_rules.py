"""根因句的成因類別分群規則（本地分法，供驗證與輸出標準句；官方分類不公開）。
2026-11-06 依訓練集 49 種 crack 句、80 種 hotspot 句逐句核對後定下。規則有順序。"""
import re

CRACK_CATS = ("crack_deep", "crack_surface")
HOTSPOT_CATS = ("hot_diode_string", "hot_cell_crack", "hot_hidden_electrical", "hot_panel_broken")
ALL_CATS = CRACK_CATS + HOTSPOT_CATS

CAT_NAME_ZH = {
    "crack_deep": "板體破裂、損傷深及導電結構",
    "crack_surface": "表層局部破損",
    "hot_diode_string": "旁路二極體導通或整串失效",
    "hot_cell_crack": "單一電池片裂紋",
    "hot_hidden_electrical": "隱裂或電性異常",
    "hot_panel_broken": "模組板破裂致導電路徑受損",
}

_DEEP = re.compile(r"導電|電流|電性|貫穿|內部|不僅止於表面|並非單純表層")
_DIODE = re.compile(r"旁路二極體|整串|該串|條狀|串內|電池串(被|停止|失效|工作|輸出|因故|本身|電性|故障|運作|電路)|該段電池串|單一電池串")
_CELL = re.compile(r"(電池片|單片電池|該片電池).*裂紋|裂紋.*電池片|熱點侷限於單一電池片")
_HIDDEN = re.compile(r"隱裂|微裂|電性異常|電性缺陷|電性參數|接觸不良|接觸電阻|串聯電阻偏高|導電性劣化|內部裂損")


def reason_category(label: str, sentence: str) -> str:
    s = (sentence or "").strip()
    if label == "crack":
        return "crack_deep" if _DEEP.search(s) else "crack_surface"
    if label == "hotspot":
        if _DIODE.search(s):
            return "hot_diode_string"
        if _CELL.search(s) and "隱裂" not in s:
            return "hot_cell_crack"
        if _HIDDEN.search(s):
            return "hot_hidden_electrical"
        return "hot_panel_broken"
    raise ValueError(label)
