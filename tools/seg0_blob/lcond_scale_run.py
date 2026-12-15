"""One arm x seed of the registered balanced trial, through the unchanged formal trainer (train_cls.py).

Only the trainer's WeightedRandomSampler is replaced, by a replay of the frozen batch table. Checks made
inside the real run: consumed indices per epoch equal the table, the class-loss weight is [1,1,1], every
batch is half hotspot at the loss call, the seed's starting model equals the small-pool trial's, and
paired rows deliver the intended pixels.
"""
import argparse, hashlib, json, math, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lcond_scale_cls import (AREA, PRIOR, SCALE, ROOT, TRAINER, GEN, N0, NS, NF, NE, STEPS, EPOCHS, SPE, ARMS,
                             ScheduleSampler, official_part, need, read, enc, sha, dg, excl)


def run(arm, seed):
    import numpy as np
    import torch
    import cv2
    from torch.optim.optimizer import register_optimizer_step_post_hook
    sys.path.insert(0, str(TRAINER/'src')); sys.path.insert(0, str(GEN))
    import spkit.train_cls as cls
    from fold_refiner_gpu_probe import card, process_memory
    need(arm in ARMS and seed in (0, 1, 2), 'unregistered arm or seed')
    need(Path(cls.__file__).resolve() == (TRAINER/'src/spkit/train_cls.py').resolve() and dg(TRAINER/'src/spkit/train_cls.py') == 'e0f5edf7b870c777621ab8a60cc33c9f85665c6a8a7d7630b1cc726212548e4c', 'wrong trainer')
    pool, img, bs = ARMS[arm]; prep = read(AREA/'prepared.json')
    for f, h in prep['files'].items():
        need(dg(AREA/f) == h, 'changed trial file: ' + f)
    if pool == 'full':
        names = [AREA/f'full_{img}_{v}' for v in ('native', 's61')]; catalog = prep['catalog']; pins = read(AREA/'pair-inputs.json'); split = AREA/'split.json'; fit = N0 + NF
    else:
        names = [PRIOR/f'{img}_{v}' for v in ('native', 's61')]; catalog = read(PRIOR/'prepared.json')['catalog']; pins = read(PRIOR/'pair-inputs.json'); split = PRIOR/'split.json'; fit = N0 + NS
    for d in names:
        for f, h in catalog[d.name].items():
            need(dg(d/f) == h, 'changed dataset: ' + d.name + '/' + f)
    frozen = read(SCALE/'frozen.json')
    with np.load(SCALE/'batch_indices.npz', allow_pickle=False) as z:
        table = z[f'{pool}_seed{seed}']
    need(sha(table.tobytes()) == frozen['schedules'][f'{pool}_seed{seed}']['draws_sha256'], 'batch table changed')
    official = np.asarray(official_part(table.tolist(), N0), np.int32)
    need(sha(official.tobytes()) == frozen['schedules'][f'{pool}_seed{seed}']['common_official_draws_sha256'], 'official draws changed')
    if arm == 'dose0':
        table = official
    need(table.shape == (STEPS, bs) and int(table.max()) < fit, 'table does not fit this arm')
    tidx = [json.loads(x) for x in (SCALE/'training_index.jsonl').read_bytes().splitlines()]
    hot = np.array([t['label'] == 'hotspot' for t in tidx[:fit]])
    need(np.all(hot[table].sum(1) == bs // 2), 'table is not half hotspot')
    prior_init = read(PRIOR/f'approved_s{seed}/observed.json')['init_model']
    out = AREA/f'{arm}_s{seed}'; need(not out.exists(), 'run directory exists; do not overwrite')
    measured = read(PRIOR/'probe_b128/observed.json')['dedicated_max'] / 2**20
    need(card()['free_mib'] >= math.ceil(measured) + 1536, 'GPU headroom below the measured requirement')
    torch.set_num_threads(2); cv2.setNumThreads(1)
    out.mkdir()
    groups = ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
    state = {'it': 0, 'init': None, 'samplers': [], 'consumed': [], 'checked': set(), 'loss_calls': 0, 'mem': [], 'logits': [], 'eval_ids': []}
    head0 = []; models = []

    def sample_mem():
        m = process_memory(); state['mem'].append(m)
        need(m['shared_bytes'] <= 512 * 2**20 and m['shared_bytes'] - state['mem'][0]['shared_bytes'] <= 256 * 2**20 and card()['free_mib'] >= 1024, 'GPU safety stop')

    real_init = cls.Net.__init__

    def init(model, *a, **kw):
        real_init(model, *a, **kw); h = hashlib.sha256()
        for k, t in sorted(model.state_dict().items()):
            h.update(k.encode()); h.update(t.detach().cpu().contiguous().numpy().tobytes())
        state['init'] = h.hexdigest(); head0.append(model.head_cls.weight.detach().cpu().clone()); models.append(model)
        model.register_forward_hook(lambda m, args, res: state['logits'].append(res[0].detach().float().cpu().numpy()) if (not m.training and state['it'] == STEPS) else None)

    def factory(weights, num_samples, replacement=True, generator=None):
        wt = torch.as_tensor(weights)
        need(int(num_samples) == fit and len(wt) == fit and bool(torch.all(wt == 1)), 'unexpected trainer sampler inputs')
        s = ScheduleSampler(table.tolist(), SPE, EPOCHS, bs); state['samplers'].append(s); return s

    real_F = cls.F

    class FProxy:
        def __getattr__(self, name):
            return getattr(real_F, name)

        def cross_entropy(self, inp, target, *a, **kw):
            w = kw.get('weight')
            if w is not None:
                need(torch.equal(w.detach().float().cpu(), torch.ones(3)), 'class-loss weight is not [1,1,1]')
                need(len(target) == bs and int((target == 1).sum()) == bs // 2 and int((target == 2).sum()) == 0, 'batch is not half hotspot at the loss')
                state['loss_calls'] += 1
            return real_F.cross_entropy(inp, target, *a, **kw)

    real_get = cls.CropDS.__getitem__; real_sim = cls.CropDS._get_sim_arr

    def get_sim(ds, k):
        ds._scale_view = int(k) + 1; return real_sim(ds, k)

    def get(ds, i):
        ds._scale_view = 0; ans = real_get(ds, i)
        if ds.train:
            state['consumed'].append(int(i)); need(int(ans[2]) == int(hot[i]), 'label at the loader differs from the frozen index')
            if i >= N0:
                need(arm != 'dose0', 'dose-0 arm drew a paired row')
                key = (int(i), ds._scale_view)
                if key not in state['checked']:
                    a = real_sim(ds, ds._scale_view - 1) if ds._scale_view else ds._get_arr()
                    need(sha(np.ascontiguousarray(a[int(ds.rows[i]['idx']), 0]).tobytes()) == pins[str(i)][img], 'paired pixels differ from the intended image'); state['checked'].add(key)
        elif state['it'] == STEPS:
            state['eval_ids'].append(int(ds.rows[i]['idx']))
        return ans

    def on_step(opt, args, kw):
        state['it'] += 1
        if state['it'] == 1:
            delta = float((models[0].head_cls.weight.detach().cpu() - head0[0]).abs().max())
            need(delta > 0 and math.isfinite(delta), 'no real optimizer update')
            need(state['init'] == prior_init, 'starting model differs from the small-pool trial for this seed')
            sample_mem(); excl(out/'first.json', {'arm': arm, 'seed': seed, 'batch': bs, 'head_change': delta, 'init_sha': state['init'], 'prepared_sha': dg(AREA/'prepared.json')})
        if state['it'] % SPE == 0:
            sample_mem()

    import torch.utils.data as tud
    real_wrs = tud.WeightedRandomSampler
    cls.Net.__init__ = init; cls.CropDS.__getitem__ = get; cls.CropDS._get_sim_arr = get_sim; cls.F = FProxy(); tud.WeightedRandomSampler = factory
    handle = register_optimizer_step_post_hook(on_step)
    argv = ['--crops', str(names[0]), '--sim-crops', str(names[1]), '--mod', 'IR', '--groups', str(groups), '--protocol', 'json', '--split-json', str(split),
            '--fold', '1', '--no-context', '--epochs', str(EPOCHS), '--bs', str(bs), '--p-sim', '0.5', '--seed', str(seed), '--anomaly-weight', '1',
            '--ckpt', 'last', '--save-epochs', str(EPOCHS), '--workers', '0', '--out', str(out)]
    excl(out/'args.json', {'argv': [str(Path(x).relative_to(ROOT)) if x.startswith(str(ROOT)) else x for x in argv], 'pool': pool, 'images': img, 'batch': bs})
    torch.cuda.reset_peak_memory_stats(); sys.argv = [cls.__file__, *argv]
    try:
        cls.main()
    finally:
        handle.remove(); tud.WeightedRandomSampler = real_wrs; cls.F = real_F
    sample_mem()
    need(state['it'] == STEPS and state['loss_calls'] == STEPS and len(state['samplers']) == 1 and state['samplers'][0].calls == EPOCHS, 'incomplete updates or sampler not consumed per epoch')
    flat = table.ravel().tolist(); per = SPE * bs
    need(state['consumed'] == flat, 'consumed indices differ from the frozen table')
    epoch_sha = [sha(np.asarray(state['consumed'][e * per:(e + 1) * per], np.int32).tobytes()) for e in range(EPOCHS)]
    need(epoch_sha == [sha(np.asarray(flat[e * per:(e + 1) * per], np.int32).tobytes()) for e in range(EPOCHS)], 'an epoch consumed a different slice')
    raw = np.concatenate(state['logits']); need(raw.shape == (NE, 3) and np.isfinite(raw).all(), 'bad final logits')  # NE already counts both views
    pc = np.load(out/f'val_probs_cls_ep{EPOCHS}.npy', allow_pickle=False); need(np.allclose(torch.from_numpy(raw).softmax(1).numpy(), pc, rtol=1e-5, atol=1e-7), 'saved probabilities differ from final outputs')
    with (names[0]/'manifest_IR.csv').open(encoding='utf-8-sig', newline='') as f:
        exam = [r for r in __import__('csv').DictReader(f) if r['key'].startswith('exam/')]
    vr = read(out/'val_rows.json')['rows']
    need(len(vr) == len(exam) == NE and [r['key'] for r in vr] == [r['key'] for r in exam] and state['eval_ids'] == [int(r['idx']) for r in exam], 'validation rows or order differ from the exam rows')
    np.save(out/'last_logits.npy', raw, allow_pickle=False)
    ck = torch.load(out/'last.pt', map_location='cpu', weights_only=True)
    need(ck['epoch'] == EPOCHS and ck['arch'] == 'convnext_tiny' and ck['no_context'] and not ck['no_feat'] and ck['in_chans'] == 1 and tuple(ck['crop_hw']) == (128, 80) and torch.equal(ck['model']['head_cls.weight'], models[0].head_cls.weight.detach().cpu()), 'bad final checkpoint')
    drawn = Counter(i for i in state['consumed'] if i >= N0)
    info = {'verified': True, 'arm': arm, 'seed': seed, 'pool': pool, 'images': img, 'batch': bs, 'epochs': EPOCHS, 'steps': state['it'], 'loss_weight': [1, 1, 1],
            'loss_calls_half_hotspot': state['loss_calls'], 'init_model': state['init'], 'init_equals_small_pool_trial': state['init'] == prior_init,
            'table_sha': sha(table.tobytes()), 'official_draws_sha': sha(official.tobytes()), 'epoch_sha': epoch_sha, 'paired_rows_drawn': len(drawn),
            'paired_draws': sum(drawn.values()), 'paired_id_views_checked': len(state['checked']), 'eval_rows': len(vr), 'logits_sha': dg(out/'last_logits.npy'),
            'weights_sha': dg(out/'last.pt'), 'runner_sha': dg(Path(__file__).resolve()), 'prepared_sha': dg(AREA/'prepared.json'),
            'dedicated_max': max(m['dedicated_bytes'] for m in state['mem']), 'shared_max': max(m['shared_bytes'] for m in state['mem']), 'torch_peak': torch.cuda.max_memory_allocated()}
    excl(out/'observed.json', info)
    print(json.dumps({k: info[k] for k in ('verified', 'arm', 'seed', 'batch', 'steps', 'paired_rows_drawn', 'dedicated_max', 'shared_max')}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--arm', required=True, choices=sorted(ARMS)); p.add_argument('--seed', type=int, required=True); a = p.parse_args(); run(a.arm, a.seed)
