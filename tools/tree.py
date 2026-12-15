#!/usr/bin/env python3
"""深度受限的目錄樹，附每個資料夾的檔案數與大小、列出大型檔案、印出 README。用法: python -I -X utf8 tools/tree.py --root <dir> [--depth 3] [--big-mb 20] [--readme]"""
import argparse, os

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--depth', type=int, default=3)
    ap.add_argument('--big-mb', type=float, default=20); ap.add_argument('--readme', action='store_true'); ap.add_argument('--max-files', type=int, default=30)
    a = ap.parse_args(); root = os.path.abspath(a.root); big = []; readmes = []
    for dp, dns, fns in os.walk(root):
        d = dp[len(root):].count(os.sep); dns.sort(); fns.sort()
        total = sum(os.path.getsize(os.path.join(dp, f)) for f in fns)
        for f in fns:
            p = os.path.join(dp, f); s = os.path.getsize(p)
            if s >= a.big_mb * 1e6: big.append((s, p))
            if f.lower().startswith('readme'): readmes.append(p)
        if d <= a.depth:
            print('  ' * d + (os.path.basename(dp) or dp) + f'/   [{len(fns)} files, {total/1e6:.1f} MB, {len(dns)} dirs]')
            if d < a.depth:
                for f in fns[:a.max_files]: print('  ' * (d + 1) + f)
                if len(fns) > a.max_files: print('  ' * (d + 1) + f'... {len(fns) - a.max_files} more')
        if d >= a.depth: dns[:] = []
    print('\n===== big files (>= %.0f MB) =====' % a.big_mb)
    for s, p in sorted(big, reverse=True): print(f'{s/1e6:10.1f} MB  {os.path.relpath(p, root)}')
    if a.readme:
        for p in readmes:
            print(f'\n===== {os.path.relpath(p, root)} =====')
            try: print(open(p, encoding='utf-8', errors='replace').read()[:12000])
            except Exception as e: print('(unreadable)', e)

if __name__ == '__main__':
    main()
