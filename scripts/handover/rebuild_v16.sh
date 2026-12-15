#!/bin/bash
# 從中間檔重產 v16_a／v16_b，逐步核對 MD5；最後兩份和實際上傳的檔逐位元相同（2026-11-16 驗證過）。
# 中間檔不進 repo，在 2026-11-16 交接包的 chain_v16/（雜湊見 docs/ops/artifacts.md）。
# 用法：bash scripts/handover/rebuild_v16.sh <chain_v16 資料夾> <官方評分套件資料夾（含 make_submission.py、test_images.csv）> <輸出資料夾>
set -euo pipefail
C=$(cd "$1" && pwd); KIT=$(cd "$2" && pwd); OUT=$3
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
md5of() { if command -v md5 >/dev/null; then md5 -q "$1"; else md5sum "$1" | cut -d' ' -f1; fi; }
check() { got=$(md5of "$1"); [ "$got" = "$2" ] || { echo "MD5 不符：$1 $got（應為 $2）"; exit 1; }; echo "通過 $1"; }
cd "$REPO"
check "$C/v12B_pre_geometry/submission.json" 76f5dd256b5ca3ace97d1320c307cd7c
python3 -I tools/compose_additions.py --base "$C/v12B_pre_geometry/submission.json" --base-md5 76f5dd256b5ca3ace97d1320c307cd7c \
  --objects "$C/completion_objects.json" --label hotspot --kit-dir "$KIT" --out "$OUT/1_comp99_pre/submission.json" > /dev/null
check "$OUT/1_comp99_pre/submission.json" 585185b70a1c539def46ccaf0994b358
python3 -I tools/compose_removal.py --base "$OUT/1_comp99_pre/submission.json" --base-md5 585185b70a1c539def46ccaf0994b358 \
  --positions "$C/crack_k12_batch.json" --key remove --expect-label crack --kit-dir "$KIT" --out "$OUT/2_v16a_pre/submission.json" > /dev/null
check "$OUT/2_v16a_pre/submission.json" 07e963a42d36fe4ef194e99feb275afd
python3 -I tools/compose_geometry.py --base "$OUT/2_v16a_pre/submission.json" --base-md5 07e963a42d36fe4ef194e99feb275afd \
  --geometry "$C/geo13/IR.json" "$C/geo13/EO.json" --parts "$C/geo_parts.json" --apply seg0,gray,EO,pseudocolor_other --kit-dir "$KIT" --out "$OUT/3_v16_a/submission.json" > /dev/null
check "$OUT/3_v16_a/submission.json" 7d17c0efee45560dd1bed534f6b3a157
python3 -I tools/compose_additions.py --base "$OUT/2_v16a_pre/submission.json" --base-md5 07e963a42d36fe4ef194e99feb275afd \
  --objects "$C/band_b_objects.json" --label hotspot --kit-dir "$KIT" --out "$OUT/4_v16b_pre/submission.json" > /dev/null
check "$OUT/4_v16b_pre/submission.json" 0b0e1f791b4254f7259ee1919e2f69b2
python3 -I tools/compose_geometry.py --base "$OUT/4_v16b_pre/submission.json" --base-md5 0b0e1f791b4254f7259ee1919e2f69b2 \
  --geometry "$C/geo13/IR.json" "$C/geo13/EO.json" --parts "$C/geo_parts.json" --apply seg0,gray,EO,pseudocolor_other --kit-dir "$KIT" --out "$OUT/5_v16_b/submission.json" > /dev/null
check "$OUT/5_v16_b/submission.json" 9683b78a4a669ba9718b6aaaddb0b52e
echo "完成：v16_a、v16_b 都和上傳檔逐位元相同"
