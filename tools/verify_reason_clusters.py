#!/usr/bin/env python3
"""列出每個成因類別底下的句子與次數（人工逐句核對用），並輸出 reason_clusters.json 到遠端 derived 目錄（不進 Git）。
用法: python -I -X utf8 tools/verify_reason_clusters.py --train <.../train> --out <derived/reason_clusters.json>"""
import argparse, json, os, collections, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.text.reason_rules import reason_category, CAT_NAME_ZH, ALL_CATS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    counts = collections.defaultdict(collections.Counter)
    for mod, cls in (("EO", "crack"), ("IR", "hotspot")):
        d = os.path.join(a.train, mod, "label")
        for f in sorted(os.listdir(d)):
            if not f.endswith(".json"):
                continue
            j = json.load(open(os.path.join(d, f), encoding="utf-8"))
            for s in j.get("shapes", []):
                if s["label"] == cls:
                    r = (s.get("reason") or "").strip()
                    counts[reason_category(cls, r)][r] += 1
    out = {}
    for cat in ALL_CATS:
        c = counts.get(cat, collections.Counter())
        tot = sum(c.values())
        print(f"\n===== {cat}（{CAT_NAME_ZH[cat]}）: {len(c)} 句 / {tot} 筆 =====")
        for s, n in c.most_common():
            print(f"  x{n:3d}  {s}")
        out[cat] = {"name_zh": CAT_NAME_ZH[cat], "sentences": [{"text": s, "count": n} for s, n in c.most_common()]}
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("\n[out]", a.out)


if __name__ == "__main__":
    main()
