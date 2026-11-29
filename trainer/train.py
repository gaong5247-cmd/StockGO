"""Train StockGO on original KataGo v7 self-play NPZ shards."""
import argparse
import random
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as TF

P, FEATURES, H, D, SCALE = 361, 361 * 8, 128, 64, 256


class GoNNUE(nn.Module):
    def __init__(self):
        super().__init__()
        self.ft = nn.Linear(FEATURES, H)
        self.hidden = nn.Linear(2 * H + 2, D)
        self.value = nn.Linear(D, 1)
        self.score = nn.Linear(D, 1)
        self.policy = nn.Linear(D, P + 1)
        self.ownership = nn.Linear(D, P)
        # A small initial feature scale avoids accumulator saturation.
        nn.init.normal_(self.ft.weight, std=0.012)
        nn.init.constant_(self.ft.bias, 0.25)

    def forward(self, x, g, quantize=False):
        x = x.reshape(-1, P, 8)
        swap = torch.cat((x[..., 4:], x[..., :4]), dim=-1)
        if quantize:
            # Straight-through quantization matching the exported int16 table.
            def q(t):
                rounded = (t * SCALE).round().clamp(-32768, 32767) / SCALE
                return t + (rounded - t).detach()
            a = TF.linear(x.flatten(1), q(self.ft.weight), q(self.ft.bias))
            b = TF.linear(swap.flatten(1), q(self.ft.weight), q(self.ft.bias))
        else:
            a = self.ft(x.flatten(1))
            b = self.ft(swap.flatten(1))
        z = self.hidden(torch.cat((a.clamp(0, 1), b.clamp(0, 1), g), dim=1)).clamp(0, 1)
        return self.value(z).tanh().squeeze(1), self.score(z).tanh().squeeze(1), self.policy(z), self.ownership(z).tanh()


def export(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def arr(t):
        return t.detach().cpu().numpy()
    def q(t):
        return np.clip(np.rint(arr(t) * SCALE), -32768, 32767).astype('<i2').tobytes()
    def fp(t):
        a = arr(t)
        if not np.isfinite(a).all():
            raise ValueError('non-finite network')
        return a.astype('<f4').tobytes()
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise ValueError('non-finite network')
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        f.write(struct.pack('<8s4I', b'SGNNUE01', FEATURES, H, D, SCALE))
        f.write(q(model.ft.weight.T.contiguous()))
        f.write(q(model.ft.bias))
        for layer in (model.hidden, model.value, model.score, model.policy):
            f.write(fp(layer.weight))
            f.write(fp(layer.bias))
    tmp.replace(path)
    print(f'Exported {path}: {path.stat().st_size:,} bytes', flush=True)


def transform(a, rot, flip):
    a = np.rot90(a.reshape(-1, 19, 19), rot, axes=(1, 2))
    if flip:
        a = a[:, :, ::-1]
    return a.reshape(-1, P)


def batches(path, batch_size, rng, validation=False):
    with np.load(path, allow_pickle=False) as data:
        packed = data['binaryInputNCHWPacked']
        g = data['globalInputNC']
        t = data['globalTargetsNC']
        policy = data['policyTargetsNCMove']
        own = data['valueTargetsNCHW']
        if (packed.ndim != 3 or packed.shape[1:] != (22, 46)
                or g.ndim != 2 or g.shape[1] != 19
                or t.ndim != 2 or t.shape[1] < 64
                or policy.ndim != 3 or policy.shape[-1] != 362
                or own.ndim != 4 or own.shape[2:] != (19, 19)
                or len({len(packed), len(g), len(t), len(policy), len(own)}) != 1):
            raise ValueError(f'{path}: unsupported KataGo v7 NPZ schema')
        # Only full 19x19, positional superko, area, no suicide/tax/encore,
        # no asymmetric playout advantage or button. Match the engine rules.
        mask = np.unpackbits(packed[:, 0], axis=1)[:, :P].all(axis=1)
        mask &= (g[:, 6] == 1) & (g[:, 7] == 0.5)
        mask &= (g[:, 8:14] == 0).all(axis=1)
        mask &= (g[:, 15:18] == 0).all(axis=1)
        mask &= (t[:, 25] > 0)
        # KataGo stores six stable game-hash chunks at C41..46.
        # Keep all positions from a game in the same partition.
        is_val = (t[:, 41].astype(np.int64) % 50) == 0
        idx = np.flatnonzero(mask & (is_val if validation else ~is_val))
        if not validation:
            rng.shuffle(idx)
        eye = np.eye(9, dtype=np.float32)
        for start in range(0, len(idx), batch_size):
            ii = idx[start:start + batch_size]
            bits = np.unpackbits(packed[ii, 1:6], axis=2)[:, :, :P]
            own_stone, opp_stone, l1, l2, l3 = bits.transpose(1, 0, 2)
            lib = np.where(l1, 1, np.where(l2, 2, np.where(l3, 3, 4)))
            codes = np.where(own_stone, lib, np.where(opp_stone, lib + 4, 0))
            pi = policy[ii, 0].astype(np.float32)
            area = own[ii, 0].astype(np.float32).reshape(-1, P)
            if not validation:
                rot, flip = int(rng.integers(4)), bool(rng.integers(2))
                codes = transform(codes, rot, flip)
                pi = np.concatenate((transform(pi[:, :P], rot, flip), pi[:, P:]), axis=1)
                area = transform(area, rot, flip)
            x = eye[codes][..., 1:].reshape(-1, FEATURES)
            globals_ = np.stack((np.clip(g[ii, 5], -4, 4), g[ii, 0]), axis=1).astype(np.float32)
            target = t[ii].astype(np.float32)
            total = pi.sum(axis=1)
            pi /= np.maximum(total[:, None], 1e-8)
            # Targets verified against KataGo trainingwrite.h:
            # C16..19 immediate MCTS value, C21 lead, C25..29 weights.
            yv = np.clip(target[:, 16] - target[:, 17], -1, 1)
            ys = np.tanh(target[:, 21] / 20)
            w = target[:, 25]
            wv = w * np.clip(1 - target[:, 24], 0, 1)
            wp = w * target[:, 26] * (total > 0)
            ws = w * target[:, 29]
            wo = w * target[:, 27]
            yield tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
                        for a in (x, globals_, yv, ys, pi, area, wv, ws, wp, wo))


def weighted(loss, weight):
    return (loss * weight).sum() / weight.sum().clamp_min(1e-8)


def compute(model, batch, device, quantize):
    x, g, yv, ys, pi, area, wv, ws, wp, wo = [a.to(device) for a in batch]
    v, s, p, o = model(x, g, quantize)
    lv = weighted((v - yv).square(), wv)
    ls = weighted(TF.smooth_l1_loss(s, ys, reduction='none'), ws)
    lp = weighted(-(pi * p.log_softmax(dim=1)).sum(dim=1), wp)
    lo = weighted((o - area).square().mean(dim=1), wo)
    loss = lv + 0.35 * ls + 0.4 * lp + 0.2 * lo
    return loss, (lv.item(), ls.item(), lp.item(), lo.item())


def choose_device(name):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    return torch.device('cpu')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--out', default='networks/stockgo-v1.nnue', type=Path)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'xpu'])
    p.add_argument('--max-steps', type=int, default=0, help='0 = no limit')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--resume', type=Path)
    p.add_argument('--no-qat', action='store_true')
    a = p.parse_args()
    if a.batch <= 0 or a.epochs <= 0 or a.max_steps < 0:
        p.error('invalid training limits')
    files = sorted(a.data.rglob('*.npz'))
    if not files:
        p.error('no NPZ files found')
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = choose_device(a.device)
    model = GoNNUE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    first, steps = 0, 0
    if a.resume:
        ck = torch.load(a.resume, map_location=device, weights_only=True)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        first, steps = int(ck['epoch']), int(ck['steps'])
        for group in opt.param_groups:
            group['lr'] = a.lr
    print(f'Device: {device} | shards: {len(files)} | QAT: {not a.no_qat}', flush=True)
    start_steps = steps
    for epoch in range(first, first + a.epochs):
        model.train()
        random.shuffle(files)
        count = 0
        for file in files:
            for batch in batches(file, a.batch, rng):
                opt.zero_grad(set_to_none=True)
                loss, parts = compute(model, batch, device, not a.no_qat)
                if not torch.isfinite(loss):
                    raise RuntimeError('non-finite loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                count += len(batch[0])
                steps += 1
                if steps == 1 or steps % 100 == 0:
                    print(f'epoch={epoch+1} step={steps} loss={loss.item():.4f} V/S/P/O={parts}', flush=True)
                if a.max_steps and steps - start_steps >= a.max_steps:
                    break
            if a.max_steps and steps - start_steps >= a.max_steps:
                break
        if not count:
            raise RuntimeError('No eligible training rows; obtain v7 data with matching rules')
        model.eval()
        val_count = 0
        val_loss = 0.0
        with torch.no_grad():
            for file in files:
                for batch in batches(file, a.batch, rng, validation=True):
                    loss, _ = compute(model, batch, device, True)
                    val_count += len(batch[0])
                    val_loss += loss.item() * len(batch[0])
        print(f'epoch={epoch+1} train_rows={count} validation_rows={val_count} '
              f'validation_loss={val_loss/max(1,val_count):.5f}' if val_count
              else f'epoch={epoch+1} train_rows={count} no validation rows', flush=True)
        export(model, a.out)
        checkpoint = a.out.with_suffix('.pt')
        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                    'epoch': epoch + 1, 'steps': steps}, checkpoint)
        if a.max_steps and steps - start_steps >= a.max_steps:
            break


if __name__ == '__main__':
    main()
