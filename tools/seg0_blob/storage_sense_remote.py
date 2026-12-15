# 經 stdin 送到 5090（只讀）：這個帳號的 Windows「儲存空間感知」設定（會不會自動清暫存資料夾），以及暫存資料夾裡本專案最舊的檔案日期。
import json, subprocess, tempfile, pathlib, time
PS = ("$p = 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\StorageSense\\Parameters\\StoragePolicy'; "
      "if (Test-Path $p) { Get-ItemProperty -Path $p | Select-Object * -ExcludeProperty PS* | ConvertTo-Json -Compress } else { 'no-key' }")
r = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, timeout=60).stdout.decode('utf-8', 'replace').strip()
A = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth'
mt = sorted((p.stat().st_mtime for p in A.rglob('*') if p.is_file()))[:1] if A.exists() else []
print(json.dumps({'storage_policy': r[:600], 'oldest_file_in_aicup_synth': time.strftime('%Y-%m-%d %H:%M', time.localtime(mt[0])) if mt else None}, ensure_ascii=False))
