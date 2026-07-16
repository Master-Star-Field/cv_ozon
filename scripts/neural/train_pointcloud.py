#!/usr/bin/env python3
"""Обучение PointNet-классификатора формы (round / not_round) для B4.

Полностью офлайн: синтетические тела (trimesh), метки — эталонным analyze_mesh
(self-labeling). Веса сохраняются в simcv/neural/weights/pointnet.pt.

    python -m scripts.neural.train_pointcloud --epochs 40 --device cuda
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from simcv.neural import pointcloud as pc


def build_dataset(n_each, seed):
    print(f"генерация синтетики (n_each={n_each})...")
    samples = pc.gen_synthetic(n_each=n_each, seed=seed)
    X, y = [], []
    for m, lab in samples:
        vp = pc.mesh_volume_points(m)
        X.append(pc.normalize_points(vp, seed=seed))
        y.append(lab)
    X = np.stack(X); y = np.array(y)
    print(f"объектов: {len(y)}  round={int(y.sum())}  not={int((1-y).sum())}")
    return X, y


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-each", type=int, default=70)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    X, y = build_dataset(args.n_each, args.seed)
    n = len(y); idx = np.random.default_rng(args.seed).permutation(n)
    ntr = int(0.85 * n)
    tr, va = idx[:ntr], idx[ntr:]

    def loader(ii, bs, shuffle):
        xs = torch.from_numpy(X[ii].transpose(0, 2, 1)).float()  # (B,3,N)
        ys = torch.from_numpy(y[ii]).long()
        return DataLoader(TensorDataset(xs, ys), batch_size=bs, shuffle=shuffle)

    train_dl = loader(tr, 32, True)
    val_dl = loader(va, 64, False)

    model = pc.build_model().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.5)
    crit = torch.nn.CrossEntropyLoss()

    t0 = time.time()
    best = 0.0
    for ep in range(args.epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(dev), yb.to(dev)
            # аугментация под инференс по силуэтному hull: джиттер точек +
            # лёгкое анизотропное масштабирование + случайный поворот вокруг Z
            xb = xb + 0.02 * torch.randn_like(xb)
            s = (0.9 + 0.2 * torch.rand(xb.size(0), 3, 1, device=dev))
            xb = xb * s
            th = torch.rand(xb.size(0), device=dev) * 6.283
            c, sn = torch.cos(th), torch.sin(th)
            xr = xb.clone()
            xr[:, 0] = c[:, None] * xb[:, 0] - sn[:, None] * xb[:, 1]
            xr[:, 1] = sn[:, None] * xb[:, 0] + c[:, None] * xb[:, 1]
            xb = xr
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward(); opt.step()
        sched.step()
        # валидация
        model.eval(); correct = tot = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(dev), yb.to(dev)
                pred = model(xb).argmax(1)
                correct += (pred == yb).sum().item(); tot += len(yb)
        acc = correct / max(tot, 1)
        if acc >= best:
            best = acc
            pc.WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), pc.WEIGHTS)
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:>3}  val_acc={acc:.3f}  best={best:.3f}")

    print(f"готово за {time.time()-t0:.1f}с; лучшая val_acc={best:.3f}; веса -> {pc.WEIGHTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
