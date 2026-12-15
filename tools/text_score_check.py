#!/usr/bin/env python3
"""用 kit 同設定的 BERTScore 驗證分群：同類句互評 vs 異類句互評；每類選 medoid 當標準句；評估候選對沖句。
用法: python -I -X utf8 tools/text_score_check.py --clusters <reason_clusters.json> [--hedge "句子" ...]"""
import argparse, json, statistics, sys, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", required=True)
    ap.add_argument("--hedge", nargs="*", default=[])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True, device=a.device)
    C = json.load(open(a.clusters, encoding="utf-8"))
    cats = list(C.keys())
    sents = {c: [x["text"] for x in C[c]["sentences"]] for c in cats}
    allS = [(c, s) for c in cats for s in sents[c]]
    cands, refs = [], []
    for ci, si in allS:
        for cj, sj in allS:
            cands.append(si)
            refs.append(sj)
    P, R, F = scorer.score(cands, refs, batch_size=128)
    n = len(allS)
    M = [[float(F[i * n + j]) for j in range(n)] for i in range(n)]
    idx = {s: i for i, (_, s) in enumerate(allS)}
    print("===== 類別間平均 BERTScore-F1（列=候選句類別，欄=參考句類別；排除自己對自己）=====")
    print(" " * 24 + "".join(f"{c[:14]:>16s}" for c in cats))
    for ci in cats:
        row = []
        for cj in cats:
            vals = [M[idx[si]][idx[sj]] for si in sents[ci] for sj in sents[cj] if si != sj]
            row.append(statistics.mean(vals) if vals else float("nan"))
        print(f"{ci:24s}" + "".join(f"{v:16.3f}" for v in row))
    print("\n===== 每類：leave-one-out 的 s（候選=該句，參考=同類其他句取最大）最小/平均；medoid 標準句 =====")
    canon = {}
    for c in cats:
        if len(sents[c]) < 2:
            canon[c] = sents[c][0]
            print(f"{c}: 只有 1 句")
            continue
        s_vals = [max(M[idx[si]][idx[sj]] for sj in sents[c] if sj != si) for si in sents[c]]
        best = max(sents[c], key=lambda si: statistics.mean(M[idx[si]][idx[sj]] for sj in sents[c] if sj != si))
        canon[c] = best
        others = {cj: statistics.mean(M[idx[best]][idx[sj]] for sj in sents[cj]) for cj in cats if cj != c}
        worst_other = max(others.items(), key=lambda kv: kv[1])
        same_mean = statistics.mean(M[idx[best]][idx[sj]] for sj in sents[c] if sj != best)
        print(f"{c}: LOO s min={min(s_vals):.3f} mean={statistics.mean(s_vals):.3f} | medoid 對同類平均={same_mean:.3f} 對最像的異類 {worst_other[0]}={worst_other[1]:.3f}")
        print(f"    medoid: {best}")
    if a.hedge:
        print("\n===== 對沖句：對各類別參考句取最大 F1 =====")
        for h in a.hedge:
            _, _, F2 = scorer.score([h] * len(cats), [sents[c] for c in cats])
            print("  " + h)
            print("    " + "  ".join(f"{c}={float(F2[i]):.3f}" for i, c in enumerate(cats)))
    outp = os.path.join(os.path.dirname(a.clusters), "canonical_sentences.json")
    json.dump(canon, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n[canonical] 已寫入", outp)


if __name__ == "__main__":
    main()
