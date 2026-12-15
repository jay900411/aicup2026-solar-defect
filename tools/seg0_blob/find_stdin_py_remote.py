# 經 stdin 送到 5090（只讀）：列出目前所有「從標準輸入跑程式」的 py311 python 程序（指令列以 ' -' 結尾），附啟動時間與父程序，找出本機已停掉、遠端還在跑的那支。
import json, subprocess
PS = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -like '*-X utf8 -*' } | "
      "ForEach-Object { $p = Get-CimInstance Win32_Process -Filter (\"ProcessId=\" + $_.ParentProcessId); "
      "[pscustomobject]@{pid=$_.ProcessId; start=$_.CreationDate.ToString('HH:mm:ss'); cmd=$_.CommandLine.Substring([Math]::Max(0, $_.CommandLine.Length - 60)); ppid=$_.ParentProcessId; pname=$p.Name; pcmd=($p.CommandLine + '').Substring(0, [Math]::Min(80, ($p.CommandLine + '').Length))} } | ConvertTo-Json -Compress")
r = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, timeout=90)
print(r.stdout.decode('utf-8', 'replace').strip() or '[]')
