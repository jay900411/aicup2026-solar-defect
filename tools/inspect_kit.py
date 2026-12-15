#!/usr/bin/env python3
"""列出 evaluation kit（或任何小型程式目錄）的內容：目錄樹、README 全文、.py/.yaml/.json/.csv/.txt 的前 N 行，並 grep 關鍵字。
用法: python -I tools/inspect_kit.py --root <dir> [--lines 200] [--grep iou,bert,class,label,threshold]
"""
import argparse, os, sys, re

TEXT_EXT = {'.md', '.txt', '.rst', '.py', '.yaml', '.yml', '.json', '.csv', '.cfg', '.ini', '.toml', '.sh', '.bat', '.ps1'}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--lines', type=int, default=200)
    ap.add_argument('--grep', default='iou,bert,class,label,threshold,match,macro,micro,average,normal,hotspot,crack,string,reason,score,lang,model')
    ap.add_argument('--max-file-kb', type=int, default=400)
    a = ap.parse_args(); root = a.root
    print(f'===== TREE {root} =====')
    for dp, dns, fns in os.walk(root):
        dns.sort(); depth = dp[len(root):].count(os.sep)
        print('  ' * depth + os.path.basename(dp) + '/')
        for fn in sorted(fns):
            p = os.path.join(dp, fn); print('  ' * (depth + 1) + f'{fn}  ({os.path.getsize(p):,} B)')
    files = [os.path.join(dp, fn) for dp, _, fns in os.walk(root) for fn in fns]
    readmes = [p for p in files if re.match(r'readme', os.path.basename(p), re.I)]
    for p in readmes:
        print(f'\n===== README FULL: {p} =====')
        try: print(open(p, encoding='utf-8', errors='replace').read())
        except Exception as e: print('(unreadable)', e)
    for p in sorted(files):
        ext = os.path.splitext(p)[1].lower()
        if ext not in TEXT_EXT or p in readmes: continue
        if os.path.getsize(p) > a.max_file_kb * 1024: print(f'\n===== SKIP (large) {p} ====='); continue
        print(f'\n===== HEAD {a.lines}: {p} =====')
        try:
            with open(p, encoding='utf-8', errors='replace') as f:
                for i, line in enumerate(f):
                    if i >= a.lines: print('... (truncated)'); break
                    print(line.rstrip('\n'))
        except Exception as e: print('(unreadable)', e)
    keys = [k.strip() for k in a.grep.split(',') if k.strip()]
    print('\n===== GREP =====')
    for p in sorted(files):
        if os.path.splitext(p)[1].lower() not in TEXT_EXT or os.path.getsize(p) > a.max_file_kb * 1024: continue
        try:
            for i, line in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
                low = line.lower()
                if any(k in low for k in keys) and len(line) < 300: print(f'{os.path.relpath(p, root)}:{i}: {line.rstrip()}')
        except Exception: pass

if __name__ == '__main__':
    main()
