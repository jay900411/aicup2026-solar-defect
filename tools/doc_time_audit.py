#!/usr/bin/env python3
"""文件時間稽核：找出 docs/ops 裡「寫的時鐘時間晚於該行實際提交時間」的地方（不可能為真＝憑感覺估的時間）。

用法：python3 -I tools/doc_time_audit.py      （有不可能的時間就以 exit 1 結束）
做法：git blame 取每一行最後被修改的提交時間（台灣時間）；寫的「年-月-日 時:分」「月/日 時:分」，或沒寫日期的「時:分x」（估的分鐘，取最早值、日期取提交當天），若晚於它 3 分鐘以上就標記。
截止時間與當時寫下的預計完成時間本來就是未來時間，含 ALLOW 關鍵字的行不算。
緣起：2026-11-15 發現標題與登記裡有 57 處時鐘時間是估的（最多晚了約 3.5 小時），已全部改成提交時間。
"""
import datetime as dt
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
FILES = ['docs/ops/experiments.md', 'docs/ops/submissions.md', 'docs/ops/backlog.md', 'docs/ops/roadmap-0.97.md']
TZ = dt.timezone(dt.timedelta(hours=8))
ALLOW = ('預計', '截止', '23:59:59', '約 11/', '重跑中')
PAT_FULL = re.compile(r'(20\d\d)-(\d\d)-(\d\d) (\d{1,2}):(\d\d)')
PAT_MD = re.compile(r'(?<![\d/])(1[0-2])/(\d{1,2}) (\d{1,2}):(\d\d)(?!\d)')
# 「06:2x」這類估的分鐘（11/20 補）：沒寫日期，取該行提交那天、分鐘取最早的 06:20 來比；比提交時間還晚就不可能為真。
PAT_APPROX = re.compile(r'(?<![\d:])(\d{1,2}):(\d)[xX](?![A-Za-z0-9])')


def blame_times(path):
    out = subprocess.run(['git', '-C', str(REPO), 'blame', '--line-porcelain', path], capture_output=True, text=True, check=True).stdout
    times, cur = [], None
    for ln in out.splitlines():
        if ln.startswith('author-time '):
            cur = int(ln.split()[1])
        elif ln.startswith('\t'):
            times.append(cur)
    return times


def claims(line):
    for m in PAT_FULL.finditer(line):
        y, mo, d, hh, mm = map(int, m.groups())
        if hh < 24:
            yield m.group(0), dt.datetime(y, mo, d, hh, mm, tzinfo=TZ)
    for m in PAT_MD.finditer(line):
        mo, d, hh, mm = map(int, m.groups())
        if hh < 24:
            yield m.group(0), dt.datetime(2026, mo, d, hh, mm, tzinfo=TZ)


def main():
    bad = 0
    for f in FILES:
        lines = (REPO/f).read_text(encoding='utf-8').splitlines()
        for i, (line, t) in enumerate(zip(lines, blame_times(f)), 1):
            if any(k in line for k in ALLOW):
                continue
            committed = dt.datetime.fromtimestamp(t, TZ)
            approx = [(m.group(0), committed.replace(hour=int(m.group(1)), minute=int(m.group(2)) * 10, second=0, microsecond=0))
                      for m in PAT_APPROX.finditer(line) if int(m.group(1)) < 24]
            # 沒寫日期：比提交時間晚 6 小時以上的，視為前一天的事，不標
            approx = [(a, w) for a, w in approx if w - committed < dt.timedelta(hours=6)]
            for text, when in list(claims(line)) + approx:
                if when > committed + dt.timedelta(minutes=3):
                    bad += 1
                    print(f'{f}:{i} 寫 {text}，但這行在 {committed:%m-%d %H:%M} 就提交了：{line.strip()[:80]}')
    print(f'不可能的時間：{bad} 處')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
