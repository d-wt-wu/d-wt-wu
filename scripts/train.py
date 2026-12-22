"""Train a tiny GPT from scratch on someone's own code and record how it learns.

    python train.py --out run.json --minutes 8 path/to/repo [path/to/repo ...]
"""

import argparse
import json
import math
import subprocess
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

CONTEXT = 160


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab, dim=128, heads=4, layers=4):
        super().__init__()
        self.embed, self.pos = nn.Embedding(vocab, dim), nn.Embedding(CONTEXT, dim)
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab, bias=False)

    def forward(self, ids):
        x = self.embed(ids) + self.pos.weight[: ids.shape[1]]
        return self.head(self.norm(self.blocks(x)))


def tidy(text):
    """Plain ASCII, half the indentation, no blank lines: easier to learn and to fit on a card."""
    text = "".join(c for c in text if c == "\n" or 32 <= ord(c) < 127)
    lines = [line.rstrip() for line in text.split("\n") if line.strip()]
    return "\n".join(" " * ((len(s) - len(s.lstrip())) // 2) + s.lstrip() for s in lines)


def read_code(repos, suffixes, exclude):
    files = []
    for repo in repos:
        names = subprocess.run(["git", "-C", repo, "ls-files"], capture_output=True, text=True, check=True).stdout
        for name in names.splitlines():
            if name.endswith(tuple(suffixes)) and not any(part in name for part in exclude):
                text = open(f"{repo}/{name}", encoding="utf-8", errors="ignore").read()
                files.append(tidy(text))
    return files


@torch.no_grad()
def write(model, chars, start, lines, width, temperature, seed):
    """Sample text and keep the probability the model gave each character it picked."""
    index = {c: i for i, c in enumerate(chars)}
    generator = torch.Generator().manual_seed(seed)
    ids, out = [index[c] for c in start], [[c, 1.0] for c in start]
    while sum(c == "\n" for c, _ in out) < lines and len(out) < lines * width:
        logits = model(torch.tensor([ids[-CONTEXT:]]))[0, -1]
        probs = F.softmax(logits / temperature, -1)
        pick = torch.multinomial(probs, 1, generator=generator).item()
        ids.append(pick)
        out.append([chars[pick], round(F.softmax(logits, -1)[pick].item(), 3)])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repos", nargs="+")
    p.add_argument("--out", default="run.json")
    p.add_argument("--minutes", type=float, default=8)
    p.add_argument("--suffixes", default=".py,.ts,.tsx")
    p.add_argument("--exclude", default="vendor/,migrations/,src/content/,docs/")
    p.add_argument("--start", default="const ")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tries", type=int, default=16)
    p.add_argument("--stages", type=int, default=7)
    a = p.parse_args()
    torch.manual_seed(a.seed)

    files = read_code(a.repos, a.suffixes.split(","), a.exclude.split(","))
    held_out = files[::12]
    train_text = "\n".join(f for i, f in enumerate(files) if i % 12)
    val_text = "\n".join(held_out)
    chars = sorted(set(train_text + val_text))
    index = {c: i for i, c in enumerate(chars)}
    train = torch.tensor([index[c] for c in train_text])
    val = torch.tensor([index[c] for c in val_text])
    model = TinyGPT(len(chars))
    params = sum(x.numel() for x in model.parameters())
    print(f"{len(files)} files, {len(train_text):,} characters, {params:,} parameters", flush=True)

    def batch(data, size):
        at = torch.randint(len(data) - CONTEXT - 1, (size,))
        return torch.stack([data[i : i + CONTEXT] for i in at]), torch.stack([data[i + 1 : i + CONTEXT + 1] for i in at])

    def loss_on(x, y):
        return F.cross_entropy(model(x).flatten(0, 1), y.flatten())

    val_batches = [batch(val, 32) for _ in range(4)]
    seconds, peak = a.minutes * 60, 3e-3
    decay = [x for x in model.parameters() if x.dim() > 1]
    rest = [x for x in model.parameters() if x.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}], lr=peak)
    # Early progress is the dramatic part, so stages bunch up near the start.
    marks = [(i / (a.stages - 1)) ** 2.6 for i in range(a.stages)]
    curve, stages, step, spent, t0 = [], [], 0, 0.0, time.time()
    while True:
        done = min((time.time() - t0 - spent) / seconds, 1)
        if len(stages) < a.stages and done >= marks[len(stages)]:
            pause = time.time()
            with torch.no_grad():
                val_loss = sum(loss_on(x, y).item() for x, y in val_batches) / len(val_batches)
            tries = [write(model, chars, a.start, 9, 68, 0.6, s) for s in range(a.tries)]
            stages.append({"step": step, "seconds": round(done * seconds), "loss": round(val_loss, 3), "tries": tries})
            print(f"--- step {step} loss {val_loss:.2f}\n" + "".join(c for c, _ in tries[0]), flush=True)
            spent += time.time() - pause
        if done >= 1:
            break
        for group in opt.param_groups:
            group["lr"] = peak * min(1, (step + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done)))
        loss = loss_on(*batch(train, 24))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        curve.append(round(loss.item(), 3))
        step += 1
    json.dump({"params": params, "characters": len(train_text), "files": len(files), "steps": step,
               "minutes": a.minutes, "curve": curve, "stages": stages}, open(a.out, "w"))


if __name__ == "__main__":
    main()
