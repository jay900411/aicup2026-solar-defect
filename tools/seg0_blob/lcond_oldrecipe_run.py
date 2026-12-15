"""One arm x seed of the old-recipe dose trial through the unchanged formal trainer (train_cls.py, --anomaly-weight 8).

Only the trainer's sampler is replaced by a replay of the frozen table. Checked inside the real run: the trainer's own
sampler weights are 8/1 by label, the class-loss weight is [1,8,8], each batch's hotspot count at the loss equals the
table's, consumed indices per epoch equal the table, the starting model equals the earlier trials', paired rows deliver
the intended pixels, and the 0% arm never draws a paired row.
"""
import argparse, hashlib, json, math, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lcond_scale_cls import PRIOR, SCALE, ROOT, TRAINER, GEN, N0, NS, NF, NE, STEPS, EPOCHS, SPE, ScheduleSampler, need, read, sha, dg, excl, lines
from lcond_scale_cls import AREA as FULL_AREA
from lcond_oldrecipe import AREA, ARMS, BASE, VAR, WEIGHT


NOFEAT_AREA = AREA.parent/'solar_oldrecipe_nofeat_v1'


def run(arm, seed, nofeat=False):
    import csv
    import numpy as np
    import torch
    import cv2
    import torch.utils.data as tud
    from torch.optim.optimizer import register_optimizer_step_post_hook
    sys.path.insert(0, str(TRAINER/'src')); sys.path.insert(0, str(GEN))
    import spkit.train_cls as cls
    from fold_refiner_gpu_probe import card, process_memory
    need(arm in ARMS and seed in (0, 1, 2), 'unregistered arm or seed')
    need(Path(cls.__file__).resolve() == (TRAINER/'src/spkit/train_cls.py').resolve() and dg(TRAINER/'src/spkit/train_cls.py') == 'e0f5edf7b870c777621ab8a60cc33c9f85665c6a8a7d7630b1cc726212548e4c', 'wrong trainer')
    kind, pool, img = ARMS[arm]; prep = read(AREA/'prepared.json')
    for f, h in prep['files'].items():
        need(dg(AREA/f) == h, 'changed trial file: ' + f)
    need(dg(AREA/'tables.npz') == prep['tables_sha256'], 'tables changed')
    if pool == 'full':
        need(dg(FULL_AREA/'prepared.json') == prep['full_prepared'], 'full datasets receipt changed')
        names = [FULL_AREA/f'full_{img}_{v}' for v in ('native', 's61')]; catalog = read(FULL_AREA/'prepared.json')['catalog']; pins = read(FULL_AREA/'pair-inputs.json'); split = FULL_AREA/'split.json'; fit = N0 + NF
    else:
        need(img == 'source' and dg(PRIOR/'prepared.json') == prep['small_prepared'], 'small datasets receipt changed')
        names = [PRIOR/f'source_{v}' for v in ('native', 's61')]; catalog = read(PRIOR/'prepared.json')['catalog']; pins = read(PRIOR/'pair-inputs.json'); split = PRIOR/'split.json'; fit = N0 + NS
    for d in names:
        for f, h in catalog[d.name].items():
            need(dg(d/f) == h, 'changed dataset: ' + d.name + '/' + f)
    with np.load(AREA/'tables.npz', allow_pickle=False) as z:
        table = z[f'{kind}_seed{seed}']
    need(sha(table.tobytes()) == prep['table_hashes'][f'{kind}_seed{seed}'] and table.shape == (STEPS, BASE + VAR) and int(table.max()) < fit, 'table does not fit this arm')
    labels = [t['label'] for t in lines(SCALE/'training_index.jsonl')][:fit]; hot = np.array([l == 'hotspot' for l in labels])
    expected_hot = hot[table].sum(1).tolist(); expected_w = torch.tensor(np.where(hot, float(WEIGHT), 1.0), dtype=torch.double)
    if kind == 'zero':
        need(int(table.max()) < N0, 'zero table contains a paired row')
    prior_init = read(PRIOR/f'approved_s{seed}/observed.json')['init_model']
    out = (NOFEAT_AREA if nofeat else AREA)/f'{arm}_s{seed}'; need(not out.exists(), 'run directory exists; do not overwrite')
    need(card()['free_mib'] >= math.ceil(read(PRIOR/'probe_b128/observed.json')['dedicated_max'] / 2**20) + 1536, 'GPU headroom below the measured requirement')
    torch.set_num_threads(2); cv2.setNumThreads(1); out.mkdir()
    groups = ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
    st = {'it': 0, 'init': None, 'samplers': [], 'consumed': [], 'checked': set(), 'loss_calls': 0, 'mem': [], 'logits': [], 'eval_ids': []}; head0 = []; models = []

    def mem():
        m = process_memory(); st['mem'].append(m)
        need(m['shared_bytes'] <= 512 * 2**20 and m['shared_bytes'] - st['mem'][0]['shared_bytes'] <= 256 * 2**20 and card()['free_mib'] >= 1024, 'GPU safety stop')

    real_init = cls.Net.__init__

    def init(model, *a, **kw):
        real_init(model, *a, **kw); h = hashlib.sha256()
        for k, t in sorted(model.state_dict().items()):
            h.update(k.encode()); h.update(t.detach().cpu().contiguous().numpy().tobytes())
        st['init'] = h.hexdigest(); head0.append(model.head_cls.weight.detach().cpu().clone()); models.append(model)
        model.register_forward_hook(lambda m, args, res: st['logits'].append(res[0].detach().float().cpu().numpy()) if (not m.training and st['it'] == STEPS) else None)

    def factory(weights, num_samples, replacement=True, generator=None):
        wt = torch.as_tensor(weights, dtype=torch.double)
        need(int(num_samples) == fit and torch.equal(wt, expected_w), 'trainer sampler weights are not the old recipe 8/1')
        s = ScheduleSampler(table.tolist(), SPE, EPOCHS, BASE + VAR); st['samplers'].append(s); return s

    real_F = cls.F

    class FProxy:
        def __getattr__(self, name):
            return getattr(real_F, name)

        def cross_entropy(self, inp, target, *a, **kw):
            w = kw.get('weight')
            if w is not None:
                need(torch.equal(w.detach().float().cpu(), torch.tensor([1.0, float(WEIGHT), float(WEIGHT)])), 'class-loss weight is not [1,8,8]')
                need(len(target) == BASE + VAR and int((target == 1).sum()) == expected_hot[st['it']] and int((target == 2).sum()) == 0, 'batch hotspot count differs from the table')
                st['loss_calls'] += 1
            return real_F.cross_entropy(inp, target, *a, **kw)

    real_get = cls.CropDS.__getitem__; real_sim = cls.CropDS._get_sim_arr

    def get_sim(ds, k):
        ds._view = int(k) + 1; return real_sim(ds, k)

    def get(ds, i):
        ds._view = 0; ans = real_get(ds, i)
        if ds.train:
            st['consumed'].append(int(i)); need(int(ans[2]) == int(hot[i]), 'label at the loader differs from the frozen index')
            if i >= N0:
                need(kind != 'zero', 'zero arm drew a paired row'); key = (int(i), ds._view)
                if key not in st['checked']:
                    a = real_sim(ds, ds._view - 1) if ds._view else ds._get_arr()
                    need(sha(np.ascontiguousarray(a[int(ds.rows[i]['idx']), 0]).tobytes()) == pins[str(i)][img], 'paired pixels differ from the intended image'); st['checked'].add(key)
        elif st['it'] == STEPS:
            st['eval_ids'].append(int(ds.rows[i]['idx']))
        return ans

    def on_step(opt, args, kw):
        st['it'] += 1
        if st['it'] == 1:
            delta = float((models[0].head_cls.weight.detach().cpu() - head0[0]).abs().max())
            need(delta > 0 and math.isfinite(delta), 'no real optimizer update'); need(st['init'] == prior_init, 'starting model differs from the earlier trials')
            mem(); excl(out/'first.json', {'arm': arm, 'seed': seed, 'head_change': delta, 'init_sha': st['init'], 'prepared_sha': dg(AREA/'prepared.json')})
        if st['it'] % SPE == 0:
            mem()

    real_wrs = tud.WeightedRandomSampler
    cls.Net.__init__ = init; cls.CropDS.__getitem__ = get; cls.CropDS._get_sim_arr = get_sim; cls.F = FProxy(); tud.WeightedRandomSampler = factory
    handle = register_optimizer_step_post_hook(on_step)
    argv = ['--crops', str(names[0]), '--sim-crops', str(names[1]), '--mod', 'IR', '--groups', str(groups), '--protocol', 'json', '--split-json', str(split), '--fold', '1',
            '--no-context', '--epochs', str(EPOCHS), '--bs', str(BASE + VAR), '--p-sim', '0.5', '--seed', str(seed), '--anomaly-weight', str(WEIGHT),
            '--ckpt', 'last', '--save-epochs', str(EPOCHS), '--workers', '0', '--out', str(out)] + (['--no-feat'] if nofeat else [])
    excl(out/'args.json', {'argv': [str(Path(x).relative_to(ROOT)) if x.startswith(str(ROOT)) else x for x in argv], 'table': kind, 'pool': pool, 'images': img})
    torch.cuda.reset_peak_memory_stats(); sys.argv = [cls.__file__, *argv]
    try:
        cls.main()
    finally:
        handle.remove(); tud.WeightedRandomSampler = real_wrs; cls.F = real_F
    mem()
    need(st['it'] == STEPS and st['loss_calls'] == STEPS and len(st['samplers']) == 1 and st['samplers'][0].calls == EPOCHS, 'incomplete updates or sampler not consumed per epoch')
    flat = table.ravel().tolist(); per = SPE * (BASE + VAR); need(st['consumed'] == flat, 'consumed indices differ from the frozen table')
    epoch_sha = [sha(np.asarray(st['consumed'][e * per:(e + 1) * per], np.int32).tobytes()) for e in range(EPOCHS)]
    need(epoch_sha == [sha(np.asarray(flat[e * per:(e + 1) * per], np.int32).tobytes()) for e in range(EPOCHS)], 'an epoch consumed a different slice')
    raw = np.concatenate(st['logits']); need(raw.shape == (NE, 3) and np.isfinite(raw).all(), 'bad final logits')  # NE counts both views
    pc = np.load(out/f'val_probs_cls_ep{EPOCHS}.npy', allow_pickle=False); need(np.allclose(torch.from_numpy(raw).softmax(1).numpy(), pc, rtol=1e-5, atol=1e-7), 'saved probabilities differ from final outputs')
    with (names[0]/'manifest_IR.csv').open(encoding='utf-8-sig', newline='') as f:
        exam = [r for r in csv.DictReader(f) if r['key'].startswith('exam/')]
    vr = read(out/'val_rows.json')['rows']
    need(len(vr) == len(exam) == NE and [r['key'] for r in vr] == [r['key'] for r in exam] and st['eval_ids'] == [int(r['idx']) for r in exam], 'validation rows or order differ from the exam rows')
    np.save(out/'last_logits.npy', raw, allow_pickle=False)
    ck = torch.load(out/'last.pt', map_location='cpu', weights_only=True)
    need(ck['epoch'] == EPOCHS and ck['arch'] == 'convnext_tiny' and ck['no_context'] and bool(ck['no_feat']) == nofeat and ck['in_chans'] == 1 and tuple(ck['crop_hw']) == (128, 80) and torch.equal(ck['model']['head_cls.weight'], models[0].head_cls.weight.detach().cpu()), 'bad final checkpoint')
    drawn = Counter(i for i in st['consumed'] if i >= N0)
    info = {'verified': True, 'arm': arm, 'seed': seed, 'no_feat': nofeat, 'table': kind, 'pool': pool, 'images': img, 'batch': BASE + VAR, 'epochs': EPOCHS, 'steps': st['it'],
            'loss_weight': [1, WEIGHT, WEIGHT], 'loss_calls_checked': st['loss_calls'], 'init_model': st['init'], 'init_equals_earlier_trials': st['init'] == prior_init,
            'table_sha': sha(table.tobytes()), 'official_base_sha': sha(np.ascontiguousarray(table[:, :BASE]).tobytes()), 'epoch_sha': epoch_sha,
            'paired_rows_drawn': len(drawn), 'paired_draws': sum(drawn.values()), 'paired_id_views_checked': len(st['checked']), 'eval_rows': len(vr),
            'logits_sha': dg(out/'last_logits.npy'), 'weights_sha': dg(out/'last.pt'), 'runner_sha': dg(Path(__file__).resolve()), 'prepared_sha': dg(AREA/'prepared.json'),
            'dedicated_max': max(m['dedicated_bytes'] for m in st['mem']), 'shared_max': max(m['shared_bytes'] for m in st['mem']), 'torch_peak': torch.cuda.max_memory_allocated()}
    excl(out/'observed.json', info)
    print(json.dumps({k: info[k] for k in ('verified', 'arm', 'seed', 'steps', 'paired_rows_drawn', 'dedicated_max', 'shared_max')}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--arm', required=True, choices=sorted(ARMS)); p.add_argument('--seed', type=int, required=True); p.add_argument('--no-feat', action='store_true')
    a = p.parse_args(); run(a.arm, a.seed, a.no_feat)
