"""Train the CNN character classifier on MNIST or an EMNIST split.

Examples:
    python train_cnn.py --dataset mnist --epochs 6
    python train_cnn.py --dataset emnist-balanced --epochs 10
    python train_cnn.py --dataset emnist-byclass --epochs 8
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hwr.charsets import CHARSETS
from hwr.data import augment_batch, load_char_dataset
from hwr.models import CharCNN, save_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    correct, preds = 0, []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].float().div(255).unsqueeze(1)
        p = model(xb).argmax(1)
        preds.append(p)
        correct += (p == y[i:i + bs]).sum().item()
    return correct / len(x), torch.cat(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="emnist-balanced", choices=list(CHARSETS))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--aug", type=float, default=1.0, help="augmentation strength (0 = off)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    xtr, ytr, classes = load_char_dataset(args.dataset, train=True)
    xte, yte, _ = load_char_dataset(args.dataset, train=False)
    print(f"{args.dataset}: {len(xtr)} train / {len(xte)} test, {len(classes)} classes")

    model = CharCNN(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(xtr) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.15)
    out = args.out or os.path.join(HERE, "models", f"cnn_{args.dataset}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = {"arch": "charcnn", "classes": classes, "dataset": args.dataset,
            "style": "mnist" if args.dataset == "mnist" else "emnist"}

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, perm, tot, n = time.time(), torch.randperm(len(xtr)), 0.0, 0
        for i in range(0, len(xtr) - args.batch_size + 1, args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb = xtr[idx].float().div(255).unsqueeze(1)
            if args.aug > 0:
                xb = augment_batch(xb, args.aug)
            xb, yb = xb.to(device), ytr[idx].to(device)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        acc, _ = evaluate(model.cpu(), xte, yte)
        model.to(device)
        print(f"epoch {epoch:2d}  loss {tot / n:.4f}  test acc {acc * 100:.2f}%  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            save_checkpoint(out, model.cpu(), {**meta, "test_acc": acc})
            model.to(device)

    # Per-class report for the best model.
    from hwr.models import load_checkpoint
    model, _ = load_checkpoint(out)
    acc, preds = evaluate(model, xte, yte)
    yt, pr = yte.numpy(), preds.numpy()
    worst = sorted(((np.mean(pr[yt == k] == k), c) for k, c in enumerate(classes)))[:8]
    print(f"\nBest test accuracy: {acc * 100:.2f}%   saved -> {out}")
    print("Hardest classes:", ", ".join(f"{c}:{a * 100:.0f}%" for a, c in worst))


if __name__ == "__main__":
    main()
