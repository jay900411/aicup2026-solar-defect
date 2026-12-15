"""正式模型快取重組：固定選取政策、完整性檢查及與基底的差分。

只使用既有模型分數，不產生影像判斷，也不修改任何來源檔案。
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from spkit.assemble import assemble, frame_of
from spkit.text.reason_rules import ALL_CATS


def load_json_strict(path):
    def unique_pairs(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError(f"duplicate JSON key: {k}")
            result[k] = v
        return result

    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"nonfinite JSON number: {text}")
        return value

    def reject_constant(text):
        raise ValueError(f"invalid JSON constant: {text}")

    with Path(path).open(encoding="utf-8-sig") as handle:
        return json.load(handle, object_pairs_hook=unique_pairs,
                         parse_float=finite_float, parse_constant=reject_constant)


def _probability(value, context):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"invalid probability: {context}")
    return float(value)


def _aligned_rows(det, rows, context):
    if not isinstance(det, dict) or not isinstance(rows, dict) or set(rows) - set(det):
        raise ValueError(f"unexpected image keys: {context}")
    result = {}
    for key, objects in det.items():
        if not isinstance(objects, list):
            raise ValueError(f"invalid detection rows: {key}")
        entries = rows.get(key, [])
        if not isinstance(entries, list):
            raise ValueError(f"invalid rows: {context} {key}")
        by_id = {}
        for entry in entries:
            if not isinstance(entry, dict) or type(entry.get("obj")) is not int:
                raise ValueError(f"noninteger obj: {context} {key}")
            i = entry["obj"]
            if i in by_id or not 0 <= i < len(objects):
                raise ValueError(f"duplicate or out-of-range obj: {context} {key} {i}")
            by_id[i] = entry
        if set(by_id) != set(range(len(objects))):
            raise ValueError(f"missing objects: {context} {key}")
        result[key] = [by_id[i] for i in range(len(objects))]
    return result


def select_topk_scores(det, scores, threshold=0.05, top_k=1):
    """每圖先排名再套門檻，同分取較小 obj。CNN 分支不參與此選取。"""
    threshold = _probability(threshold, "threshold")
    if threshold <= 0 or type(top_k) is not int or top_k < 1:
        raise ValueError("threshold must be positive and top_k must be a positive integer")
    aligned = _aligned_rows(det, scores, "VLM")
    output = {}
    for key, entries in aligned.items():
        values = [_probability(r.get("p_det"), f"{key}/{r['obj']}") for r in entries]
        selected = set(sorted(range(len(values)), key=lambda i: (-values[i], i))[:top_k])
        output[key] = [{"obj": i, "p_det": p if i in selected and p >= threshold else 0.0}
                       for i, p in enumerate(values)]
    return output


def select_mixed_vlm_scores(dets, sources):
    """固定 EO 原模型 .05/top-1，IR adapter .5/不限每圖數量；來源須先通過身分驗證。"""
    eo = select_topk_scores(dets['EO'], sources['frozen']['EO'], .05, 1)
    ir_cap = max(1, max(map(len, dets['IR'].values()), default=0))
    ir = select_topk_scores(dets['IR'], sources['adapter']['IR'], .5, ir_cap)
    return eo, ir


def restore_raw_scores(det, scores, raw_scores):
    """按原 det 列序核對六位小數 JSON，改用未四捨五入分數排名及比較門檻。"""
    aligned = _aligned_rows(det, scores, 'VLM raw-score check')
    if len(raw_scores) != sum(map(len, det.values())):
        raise ValueError('raw score count differs from detection count')
    output = {}
    index = 0
    for key, entries in aligned.items():
        output[key] = []
        for entry in entries:
            raw = _probability(raw_scores[index], f'raw score {index}')
            encoded = _probability(entry.get('p_det'), f'JSON score {index}')
            if abs(raw - encoded) > 5.1e-7:
                raise ValueError(f'raw/JSON score mismatch at row {index}')
            output[key].append({'obj': entry['obj'], 'p_det': raw})
            index += 1
    return output


def _validate_classifier(det, cls, context):
    for key, entries in _aligned_rows(det, cls, context).items():
        for entry in entries:
            for field, size in (("p_cls", 3), ("p_cat", len(ALL_CATS))):
                v = entry.get(field)
                if not isinstance(v, list) or len(v) != size:
                    raise ValueError(f"invalid {field} length: {context} {key}")
                for p in v:
                    _probability(p, f"{context} {key} {field}")
                if not math.isclose(sum(v), 1.0, abs_tol=1e-3):
                    raise ValueError(f"invalid {field} total: {context} {key}")


def _geometry(det):
    geometry = {}
    frames = set()
    for key, objects in det.items():
        frame = frame_of(key)
        if frame in frames:
            raise ValueError(f"duplicate frame stem: {frame}")
        frames.add(frame)
        geometry[key] = []
        for obj in objects:
            points = obj.get("points")
            if not isinstance(points, list) or len(points) < 3:
                raise ValueError(f"invalid geometry: {key}")
            for point in points:
                if not isinstance(point, list) or len(point) != 2 or any(
                    type(x) not in (int, float) or not math.isfinite(x) for x in point
                ):
                    raise ValueError(f"nonfinite geometry: {key}")
            geometry[key].append(points)
    return geometry


def build_candidate(*, det_eo, det_ir, score_det, cls_eo, cls_ir, sentences,
                    baseline, config, scores, threshold=0.05, top_k=1):
    """先無 VLM 重建基底等值，再組裝候選；回傳 submission、完整 filtered pdet、audit。"""
    if set(det_eo) & set(det_ir):
        raise ValueError("EO and IR image keys overlap")
    if _geometry(det_eo) != _geometry(score_det):
        raise ValueError("VLM score geometry differs from the baseline detection geometry")
    _geometry(det_ir)
    _validate_classifier(det_eo, cls_eo, "EO classifier")
    _validate_classifier(det_ir, cls_ir, "IR classifier")
    for field in ("base_sub", "mc_eo", "mc_ir", "relhot_ir", "vlm_eo_pdet",
                  "diode_band_thr", "hedge", "pdet_eo", "pdet_ir", "rule_cls_ir"):
        if config.get(field) is not None and config.get(field) != "":
            raise ValueError(f"unsupported cached pipeline option: {field}")
    if config.get("cat_mode", "rule") != "rule":
        raise ValueError("only the existing rule-mode baseline is supported")
    for cat in ALL_CATS:
        if not isinstance(sentences.get(cat), str) or not sentences[cat].strip():
            raise ValueError(f"missing canonical sentence: {cat}")
    thr_hot = _probability(config.get("thr_hotspot", .5), "thr_hotspot")
    thr_crack = _probability(config.get("thr_crack", .5), "thr_crack")
    rule_thr = config.get("rule_thr_hot")
    if rule_thr is not None:
        rule_thr = _probability(rule_thr, "rule_thr_hot")

    def render(pdet=None):
        raw = assemble(det_eo, cls_eo, det_ir, cls_ir, sentences,
                       thr_hot=thr_hot, thr_crack=thr_crack, cat_mode="rule", round_coords=1,
                       pdet_eo=pdet, thr_det_crack=threshold,
                       rule_cls_ir=cls_ir if rule_thr is not None else None, rule_thr_hot=rule_thr)
        return {k: [{name: value for name, value in obj.items() if name != "cat"}
                    for obj in objects] for k, objects in raw.items()}

    if render() != baseline:
        raise ValueError("baseline reconstruction differs: check cached parameters, inputs and canonical sentences")
    selected = select_topk_scores(det_eo, scores, threshold, top_k)
    candidate = render(selected)
    changes = collections.Counter()
    reason_changes = {"EO": 0, "IR": 0}
    added = overlap = 0
    first_crack_frames = {
        frame_of(k) for k in det_eo
        if not any(o["label"] == "crack" for o in baseline[k])
        and any(o["label"] == "crack" for o in candidate[k])
    }
    for k, before in baseline.items():
        after = candidate[k]
        if len(before) != len(after):
            raise ValueError(f"object count changed: {k}")
        mod = "EO" if k in det_eo else "IR"
        new_in_image = 0
        for i, (old, new) in enumerate(zip(before, after)):
            if old["points"] != new["points"]:
                raise ValueError(f"geometry changed: {k}/{i}")
            if old["label"] != new["label"]:
                if mod != "EO" or (old["label"], new["label"]) != ("solar_panel", "crack"):
                    raise ValueError(f"unexpected label change: {k}/{i}")
                if selected[k][i]["p_det"] < threshold:
                    raise ValueError(f"new crack not selected by VLM: {k}/{i}")
                added += 1
                new_in_image += 1
                changes[f"{mod}:{old['label']}->{new['label']}"] += 1
            elif old.get("reason") != new.get("reason"):
                if mod != "IR" or new["label"] != "hotspot" or frame_of(k) not in first_crack_frames:
                    raise ValueError(f"unexpected reason change: {k}/{i}")
                reason_changes[mod] += 1
            if mod == "EO" and old["label"] == "crack" and selected[k][i]["p_det"] >= threshold:
                overlap += 1
        if new_in_image > top_k:
            raise ValueError(f"too many new cracks: {k}")
    counts = collections.Counter(o["label"] for objects in candidate.values() for o in objects)
    report = {
        "frames": len(candidate), "objects": sum(map(len, candidate.values())),
        "counts": dict(counts), "vlm_candidates": sum(r["p_det"] >= threshold for rs in selected.values() for r in rs),
        "added_cracks": added, "vlm_cnn_overlap": overlap, "label_changes": dict(changes),
        "reason_changes": reason_changes, "first_crack_frames": len(first_crack_frames),
        "baseline_reconstruction_equal": True, "all_points_unchanged": True, "ir_labels_unchanged": True,
    }
    return candidate, selected, report


def select_relhot_top1(det, relhot, threshold=0.3):
    """等同 tools/merge_relhot.py（k=1、mode=or）：每圖依 p_rel 由高到低、同分保留 relhot 檔順序，第一名 ≥ 門檻才選。"""
    threshold = _probability(threshold, 'relhot threshold')
    if not isinstance(relhot, dict) or set(relhot) != set(det):
        raise ValueError('relhot image keys differ from detections')
    output = {}
    for key, objects in det.items():
        entries = relhot[key]
        if not isinstance(objects, list) or not isinstance(entries, list):
            raise ValueError(f'invalid relhot rows: {key}')
        ids = []
        scores = {}
        for entry in entries:
            if not isinstance(entry, dict) or type(entry.get('obj')) is not int:
                raise ValueError(f'noninteger relhot obj: {key}')
            ids.append(entry['obj'])
            scores[entry['obj']] = _probability(entry.get('p_rel'), f'relhot {key}/{entry["obj"]}')
        if sorted(ids) != list(range(len(objects))):
            raise ValueError(f'relhot objects missing or duplicated: {key}')
        ordered = sorted(ids, key=lambda i: -scores[i])
        chosen = ordered[0] if ordered and scores[ordered[0]] >= threshold else None
        output[key] = [{'obj': i, 'p_det': 1.0 if i == chosen else 0.0} for i in range(len(objects))]
    return output


def audit_ir_additions(reference, candidate):
    """候選相對基準只能把 IR 的正常模組改成帶成因的熱點；EO、框、物件數與既有異常一律不變。"""
    if not isinstance(reference, dict) or not isinstance(candidate, dict) or set(reference) != set(candidate):
        raise ValueError('candidate image keys differ from the reference')
    added = 0
    for key, old_objects in reference.items():
        new_objects = candidate[key]
        if not isinstance(old_objects, list) or not isinstance(new_objects, list) or len(old_objects) != len(new_objects):
            raise ValueError(f'object count changed: {key}')
        is_ir = key.startswith('test/IR/image/')
        if not is_ir and not key.startswith('test/EO/image/'):
            raise ValueError(f'unexpected image key: {key}')
        for i, (old, new) in enumerate(zip(old_objects, new_objects)):
            if old.get('points') != new.get('points'):
                raise ValueError(f'geometry changed: {key}/{i}')
            if old == new:
                continue
            if not is_ir:
                raise ValueError(f'EO output changed: {key}/{i}')
            if set(old) != {'label', 'points'} or old['label'] != 'solar_panel':
                raise ValueError(f'existing anomaly changed: {key}/{i}')
            reason = new.get('reason')
            if set(new) != {'label', 'points', 'reason'} or new['label'] != 'hotspot' or not isinstance(reason, str) or not reason.strip():
                raise ValueError(f'unexpected IR change: {key}/{i}')
            added += 1
    return {'added_hotspots': added, 'frames': len(candidate), 'objects': sum(map(len, candidate.values())),
            'eo_unchanged': True, 'geometry_unchanged': True, 'existing_anomalies_unchanged': True}


def audit_ir_removals(reference, candidate):
    """候選相對基準只能把 IR 熱點改回不帶成因的正常模組；EO、框、物件數與其他物件一律不變。"""
    if not isinstance(reference, dict) or not isinstance(candidate, dict) or set(reference) != set(candidate):
        raise ValueError('candidate image keys differ from the reference')
    removed = 0
    for key, old_objects in reference.items():
        new_objects = candidate[key]
        if not isinstance(old_objects, list) or not isinstance(new_objects, list) or len(old_objects) != len(new_objects):
            raise ValueError(f'object count changed: {key}')
        is_ir = key.startswith('test/IR/image/')
        if not is_ir and not key.startswith('test/EO/image/'):
            raise ValueError(f'unexpected image key: {key}')
        for i, (old, new) in enumerate(zip(old_objects, new_objects)):
            if old.get('points') != new.get('points'):
                raise ValueError(f'geometry changed: {key}/{i}')
            if old == new:
                continue
            if not is_ir or old.get('label') != 'hotspot' or new != {'label': 'solar_panel', 'points': old['points']}:
                raise ValueError(f'unexpected change: {key}/{i}')
            removed += 1
    return {'removed_hotspots': removed, 'frames': len(candidate), 'objects': sum(map(len, candidate.values())),
            'eo_unchanged': True, 'geometry_unchanged': True}


def restrict_ir_hotspots(reference, keep_keys):
    """只在 keep_keys 指定的 IR 影像保留熱點；其他 IR 影像的熱點改回正常。用於按影像屬性的域診斷。"""
    import copy
    if not isinstance(keep_keys, (set, frozenset)):
        raise ValueError('keep_keys must be a set of IR image keys')
    ir_keys = {k for k in reference if k.startswith('test/IR/image/')}
    if not keep_keys <= ir_keys:
        raise ValueError('keep_keys must be existing IR image keys')
    candidate = copy.deepcopy(reference)
    kept = 0
    for key in ir_keys:
        for i, obj in enumerate(candidate[key]):
            if obj.get('label') != 'hotspot':
                continue
            if key in keep_keys:
                kept += 1
            else:
                candidate[key][i] = {'label': 'solar_panel', 'points': copy.deepcopy(obj['points'])}
    audit = audit_ir_removals(reference, candidate)
    audit.update(kept_hotspots=kept, kept_images=len(keep_keys))
    return candidate, audit


def build_ir_detector_candidate(*, reference, union, det_ir, baseline_scores):
    """從已驗證的聯集移除 CNN-only IR 熱點；EO、框與保留熱點文字全不變。"""
    import copy
    if set(reference)!=set(union):
        raise ValueError('reference and union image keys differ')
    eo_keys={k for k in reference if k.startswith('test/EO/image/')}
    ir_keys={k for k in reference if k.startswith('test/IR/image/')}
    if eo_keys|ir_keys!=set(reference) or set(det_ir)!=ir_keys:
        raise ValueError('invalid modality keys or missing IR detections')
    for keys in (eo_keys,ir_keys):
        _geometry({k:reference[k] for k in keys})
        _geometry({k:union[k] for k in keys})
    raw_geometry=_geometry(det_ir)
    aligned=_aligned_rows(det_ir,baseline_scores,'baseline IR')
    candidate=copy.deepcopy(union)
    removed=retained=extras=0
    for key in eo_keys:
        if union[key]!=reference[key]: raise ValueError('EO output changed between references')
    for key in ir_keys:
        original=reference[key]; objects=union[key]
        points=[[[round(float(x),1),round(float(y),1)] for x,y in quad] for quad in raw_geometry[key]]
        if points!=[o['points'] for o in objects] or len(objects)<len(original):
            raise ValueError('union geometry differs from the detector source')
        for i,(obj,entry) in enumerate(zip(objects,aligned[key])):
            p=_probability(entry.get('p_det'),f'baseline IR {key}/{i}')
            if p not in (0.0,1.0): raise ValueError('baseline membership must be binary')
            selected=p==1.0
            if obj.get('label') not in ('solar_panel','hotspot'):
                raise ValueError('unexpected IR label')
            if obj['label']=='hotspot' and (not isinstance(obj.get('reason'),str) or not obj['reason'].strip()):
                raise ValueError('missing hotspot reason')
            if obj['label']=='solar_panel' and set(obj)!={'label','points'}:
                raise ValueError('normal object contains unexpected fields')
            if obj['label']=='hotspot' and set(obj)!={'label','points','reason'}:
                raise ValueError('hotspot contains unexpected fields')
            old_hot=False
            if i<len(original):
                old=original[i]
                if old.get('label') not in ('solar_panel','hotspot') or old['points']!=obj['points']:
                    raise ValueError('existing IR geometry or labels changed')
                old_hot=old['label']=='hotspot'
                if old_hot and old!=obj: raise ValueError('existing hotspot reason changed')
            else:
                if not selected: raise ValueError('extra object is not from the baseline detector')
                extras+=1
            expected='hotspot' if old_hot or selected else 'solar_panel'
            if obj['label']!=expected: raise ValueError('union labels cannot be reconstructed from its sources')
            if selected:
                retained+=1
            elif obj['label']=='hotspot':
                candidate[key][i]={'label':'solar_panel','points':copy.deepcopy(obj['points'])}
                removed+=1
    return candidate,{
        'frames':len(candidate),'objects':sum(map(len,candidate.values())),
        'counts':dict(collections.Counter(o['label'] for objects in candidate.values() for o in objects)),
        'removed_cnn_only_hotspots':removed,'retained_detector_hotspots':retained,'extra_baseline_objects':extras,
        'eo_equal_to_reference':True,'all_points_equal_to_union':True,'retained_hotspot_reasons_unchanged':True,
        'union_reconstruction_equal':True,
    }


def finalize_candidate(candidate, selected, manifest, out_dir, kit_script, test_images, *, score_filename='pdet_eo_vlm_top1.json'):
    """只有官方 checker 成功且來源未改變，才將候選命名為 submission.json。"""
    if score_filename not in ('pdet_eo_vlm_top1.json','pdet_ir_baseline.json','pdet_ir_relhot_top1.json','ir_domain_keep.json'):
        raise ValueError('unsupported score artifact filename')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    pending = out/'submission.candidate.json'
    pending.write_text(json.dumps(candidate, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    (out/score_filename).write_text(json.dumps(selected, allow_nan=False), encoding='utf-8')
    result = subprocess.run(
        [sys.executable, '-I', '-X', 'utf8', str(Path(kit_script).resolve()), '--check', str(pending.resolve()),
         '--test-images', str(Path(test_images).resolve())],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120,
    )
    (out/'kit_check.log').write_text(result.stdout + '\n' + result.stderr, encoding='utf-8')
    if result.returncode != 0:
        raise RuntimeError(f'official kit failed with exit={result.returncode}; no submission published')
    for info in manifest.get('inputs', {}).values():
        if hashlib.sha256(Path(info['path']).read_bytes()).hexdigest() != info['sha256']:
            raise ValueError(f"source changed during build: {info['path']}")
    content = pending.read_bytes()
    report = dict(manifest, status='verified', kit_exit=result.returncode, output={
        'file': 'submission.json', 'bytes': len(content),
        'md5': hashlib.md5(content).hexdigest(), 'sha256': hashlib.sha256(content).hexdigest(),
    })
    (out/'manifest.pending.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    pending.rename(out/'submission.json')
    (out/'manifest.pending.json').rename(out/'manifest.json')
    return report
