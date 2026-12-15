"""上傳結果回來後的重新校準（11/13）：把一份上傳相對底版的實測熱點淨命中數，加進評估器的校準，重做熱點全面最佳化。

用法（本機）：python3 -I tools/recalibrate_from_upload.py --hot <該份 TIoU_hotspot> --p-file <該份熱點數> \
    --hot-base <底版 TIoU_hotspot> --p-base <底版熱點數> --batch <該份相對 B 的 {add, remove}，5090 上的相對路徑> \
    --scores <分數檔，5090 上的相對路徑> --out-batch <新批次，5090 上的相對路徑> --eval-src tools/seg0_score_eval.py \
    --ssh-control <ControlPath> --host <主機別名> --py <5090 的 python 路徑> [--name file3] [--g 1215]
換算：T＝TIoU_hotspot×(P＋G)／2；淨命中＝T(該份)－T(底版)。兩份的框必須相同，淨命中才只反映熱點的加入／拿掉。
輸出：新的校準、該約束的留一誤差、新最佳化的加入／拿掉數與預期熱點、和原批次的差異比例。新批次寫在 5090（不覆寫）。
只用帶層級的公開分數與我們自己的模型分數，不逐個使用任何測試標註。
"""
import argparse, json, pathlib, subprocess, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hot', type=float, required=True); ap.add_argument('--p-file', type=int, required=True)
    ap.add_argument('--hot-base', type=float, required=True); ap.add_argument('--p-base', type=int, required=True)
    ap.add_argument('--batch', required=True); ap.add_argument('--scores', required=True); ap.add_argument('--out-batch', required=True)
    ap.add_argument('--eval-src', type=pathlib.Path, required=True)
    ap.add_argument('--ssh-control', required=True); ap.add_argument('--host', required=True); ap.add_argument('--py', required=True)
    ap.add_argument('--name', default='upload'); ap.add_argument('--g', type=float, default=1215.0)
    a = ap.parse_args()
    t_file = a.hot * (a.p_file + a.g) / 2; t_base = a.hot_base * (a.p_base + a.g) / 2
    net = t_file - t_base
    prefix = (f"SCORES = {a.scores!r}; KIND = 'logit'; WRITE = True; OUT = {a.out_batch!r}\n"
              f"NET_CONSTRAINTS = [{{'name': {a.name!r}, 'batch': {a.batch!r}, 'net_hits': {net!r}}}]\n")
    script = prefix + a.eval_src.read_text(encoding='utf-8')
    cmd = ['ssh', '-T', '-o', f'ControlPath={a.ssh_control}', '-o', 'ProxyCommand=false', '-o', 'BatchMode=yes', a.host, f'{a.py} -I -B -X utf8 -']
    r = subprocess.run(cmd, input=script, capture_output=True, text=True, encoding='utf-8')
    if r.returncode != 0:
        raise SystemExit('remote evaluator failed\n' + r.stdout[-2000:] + r.stderr[-2000:])
    rep = json.loads(r.stdout[r.stdout.index('{'):])
    fb = rep['from_B']
    print(json.dumps({'net_hits_measured': round(net, 1), 'T_file': round(t_file, 1), 'T_base': round(t_base, 1),
                      'calib_ab': rep['calib_ab'], 'net_constraint': rep.get('net_constraints'), 'max_loo': rep['max_loo'],
                      'A_net_pred': rep['A_net_pred'], 'add': fb['add'], 'remove': fb['remove'], 'add_rate': fb['add_rate'],
                      'remove_rate': fb['remove_rate'], 'expected_hotspot': fb['expected_hotspot'],
                      'gain_over_B': fb['expected_total_gain_over_B'], 'written': rep.get('written')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
