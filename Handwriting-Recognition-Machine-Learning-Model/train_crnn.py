"""Train the CRNN (CNN + BiLSTM + CTC) for handwritten words and sentences.

By default it trains on synthetic handwritten lines composed on the fly from
EMNIST glyphs (no extra download).  Real data, such as IAM lines, can be mixed
in with --real train.tsv (one ``image_path<TAB>text`` per line).

Examples:
    python train_crnn.py --epochs 16
    python train_crnn.py --real iam/train.tsv --real-val iam/val.tsv --resume models/crnn.pt
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from hwr.charsets import CRNN_ALPHABET
from hwr.data import (FontLineDataset, RealLineDataset, SyntheticLineDataset, build_glyph_bank,
                      collate_lines, find_fonts)
from hwr.models import CRNN, ctc_greedy_decode, load_checkpoint, save_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, loader, device, show=0):
    model.eval()
    chars = errs = words = word_ok = lines = line_ok = 0
    shown = 0
    for x, _, _, widths, texts in loader:
        logits = model(x.to(device)).cpu()
        preds = ctc_greedy_decode(logits, CRNN_ALPHABET, CRNN.output_length(widths))
        for (p, _), t in zip(preds, texts):
            errs += edit_distance(p, t)
            chars += len(t)
            pw, tw = p.split(), t.split()
            words += len(tw)
            word_ok += sum(a == b for a, b in zip(pw, tw))
            lines += 1
            line_ok += p == t
            if shown < show:
                print(f"   gt: {t!r:34s} pred: {p!r}")
                shown += 1
    return {"cer": errs / max(chars, 1), "wacc": word_ok / max(words, 1),
            "line_acc": line_ok / max(lines, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--samples", type=int, default=20000, help="synthetic lines per epoch")
    ap.add_argument("--val-samples", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--width", type=int, default=160, help="CNN channels in the top layers")
    ap.add_argument("--mid", type=int, default=96, help="CNN channels in the middle layers")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--font-ratio", type=float, default=0.35,
                    help="extra lines rendered with handwriting fonts, as a fraction of "
                         "--samples (0 disables; needs the fonts installed)")
    ap.add_argument("--real", help="TSV of real training lines (image<TAB>text)")
    ap.add_argument("--real-val", help="TSV of real validation lines")
    ap.add_argument("--resume", help="checkpoint to fine-tune from")
    ap.add_argument("--out", default=os.path.join(HERE, "models", "crnn.pt"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_bank = build_glyph_bank(train=True, per_class=2000)
    val_bank = build_glyph_bank(train=False, per_class=300)  # unseen writers
    train_sets = [SyntheticLineDataset(train_bank, args.samples, seed=None)]
    fonts = find_fonts() if args.font_ratio > 0 else []
    if fonts:
        print(f"handwriting fonts: {[os.path.basename(f) for f in fonts]}")
        train_sets.append(FontLineDataset(fonts, int(args.samples * args.font_ratio)))
    if args.real:
        real = RealLineDataset(args.real)
        print(f"real training lines: {len(real)}")
        train_sets.append(real)
    train_ds = ConcatDataset(train_sets)
    val_ds = (RealLineDataset(args.real_val, augment=False) if args.real_val else
              SyntheticLineDataset(val_bank, args.val_samples, seed=12345, augment=False))

    kw = dict(collate_fn=collate_lines, num_workers=args.workers,
              persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, 128, shuffle=False, **kw)

    if args.resume:
        model, _ = load_checkpoint(args.resume, device)
    else:
        model = CRNN(len(CRNN_ALPHABET), hidden=args.hidden, width=args.width, mid=args.mid).to(device)
    print(f"CRNN parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.epochs * len(train_dl), pct_start=0.1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    meta = {"arch": "crnn", "alphabet": CRNN_ALPHABET, "height": 32,
            "hidden": model.rnn.hidden_size, "width": model.rnn.input_size,
            "mid": model.cnn[4][0].out_channels}

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, targets, tlen, widths, _ in train_dl:
            logits = model(x.to(device))                       # (B, T, C)
            log_probs = logits.log_softmax(-1).permute(1, 0, 2)  # (T, B, C)
            in_len = torch.clamp(CRNN.output_length(widths), max=logits.shape[1])
            loss = ctc(log_probs, targets, in_len, tlen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        m = evaluate(model, val_dl, device, show=3 if epoch % 5 == 0 else 0)
        print(f"epoch {epoch:2d}  ctc {tot / n:.3f}  val CER {m['cer'] * 100:.2f}%  "
              f"word acc {m['wacc'] * 100:.1f}%  line acc {m['line_acc'] * 100:.1f}%  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if m["cer"] < best:
            best = m["cer"]
            save_checkpoint(args.out, model.cpu(), {**meta, **{f"val_{k}": v for k, v in m.items()}})
            model.to(device)
    print(f"\nBest val CER {best * 100:.2f}%  saved -> {args.out}")


if __name__ == "__main__":
    main()
