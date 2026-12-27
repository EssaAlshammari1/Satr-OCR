"""Train the CNN.

  python -m ocr.train            teach the current model your new data (minutes)
  python -m ocr.train --scratch  train on every dataset from random weights (hours)

A --scratch run saves its place every few minutes. If it is stopped, run it again and it
continues from there. Add --restart to begin from zero instead.
"""
import argparse
import copy
import json
import math
import msvcrt
import os
import random
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import data, mydata
from .config import CHECKPOINT, DATA_HOME, HEIGHT, MODEL_FILE, PREVIOUS_MODEL_FILE, STATUS_FILE
from .model import SHAPE, LineCNN, decode, load_model, save_model
from .text import BASE_CHARS, flip

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLUMNS = 20000  # picture columns per batch: wide lines -> smaller batches
SAVE_EVERY = 240  # seconds between saves of an unfinished --scratch run
started = time.time()


def only_one():
    """Two trainings at once would overwrite each other's files. Windows frees the lock if we crash."""
    DATA_HOME.mkdir(parents=True, exist_ok=True)
    f = open(DATA_HOME / "training.lock", "a+b")
    try:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        sys.exit("Training is already running. Wait for it to finish, then try again.")
    return f


def report(stage, fraction, state="running", **extra):
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_FILE.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"state": state, "stage": stage, "fraction": round(fraction, 4), "pid": os.getpid(),
                               "seconds": round(time.time() - started), **extra}, ensure_ascii=False), encoding="utf-8")
    for _ in range(20):  # Windows refuses to replace a file while the website is reading it
        try:
            tmp.replace(STATUS_FILE)
            break
        except PermissionError:
            time.sleep(0.05)


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def stack(images):
    """Put pictures of different widths into one block, padded with paper."""
    w = max(im.shape[1] for im in images)
    x = np.zeros((len(images), 1, HEIGHT, (w + 7) // 8 * 8), np.uint8)
    for k, im in enumerate(images):
        x[k, 0, :, :im.shape[1]] = im
    return torch.from_numpy(x)


def to_batch(images):
    return stack(images).to(DEVICE).float() / 255


def ahead(make, items, workers=3, waiting=8):
    """Prepare batches in the background, so the graphics card never has to wait for them."""
    with ThreadPoolExecutor(workers) as pool:
        queue, items = deque(), iter(items)
        try:
            while True:
                while len(queue) < waiting and (item := next(items, None)) is not None:
                    queue.append(pool.submit(make, item))
                if not queue:
                    return
                yield queue.popleft().result()
        finally:
            for f in queue:
                f.cancel()


def wobble(im):
    """Vary a real sample a little, so a small set of them teaches more."""
    h, w = im.shape
    if random.random() < 0.7:
        slant, squeeze = random.gauss(0, 0.12), random.uniform(0.85, 1.0)
        drop = random.uniform(0, 1 - squeeze) * h
        m = np.float32([[1, slant, max(0, -slant) * h], [0, squeeze, drop]])
        im = cv2.warpAffine(im, m, (int(w + abs(slant) * h) + 1, h))
        wave = np.sin(np.linspace(0, random.uniform(2, 5) * np.pi, im.shape[1]) + random.uniform(0, 6)) * random.uniform(0, 1.6)
        xs, ys = np.meshgrid(np.arange(im.shape[1], dtype=np.float32), np.arange(h, dtype=np.float32))
        im = cv2.remap(im, xs, ys + wave.astype(np.float32), cv2.INTER_LINEAR)
    if random.random() < 0.35:
        k = np.ones((2, 2), np.uint8)
        im = cv2.dilate(im, k) if random.random() < 0.7 else np.maximum(cv2.erode(im, k), im // 2)
    return im


def augment(x):
    n = len(x)
    r = lambda *s: torch.rand(*s, device=x.device)
    if random.random() < 0.7:
        x = F.interpolate(x, size=(HEIGHT, max(16, int(x.shape[3] * random.uniform(0.88, 1.15)) // 4 * 4)),
                          mode="bilinear", align_corners=False)
    if random.random() < 0.25:
        x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1)), 3, 1)
    x = x.clamp(0, 1) ** (0.6 + r(n, 1, 1, 1))
    x = x * (0.65 + 0.35 * r(n, 1, 1, 1)) + torch.randn_like(x) * 0.07 * r(n, 1, 1, 1)
    specks = (r(*x.shape) < 0.002 * r(n, 1, 1, 1)).float()
    return (x + specks * 0.7).clamp(0, 1)


def batches(sources, rng):
    """One shuffled pass. sources: [(Lines, how many to draw)]. Similar widths go together."""
    picks = []
    for k, (lines, count) in enumerate(sources):
        n = len(lines)
        if n:
            idx = np.concatenate([rng.permutation(n) for _ in range(math.ceil(count / n))])[:count]
            picks += [(k, int(i)) for i in idx]
    rng.shuffle(picks)
    out = []
    for s in range(0, len(picks), 6000):
        pool = sorted(picks[s:s + 6000], key=lambda p: sources[p[0]][0].widths[p[1]])
        cur, width = [], 0
        for p in pool:
            w = int(sources[p[0]][0].widths[p[1]])
            if cur and (max(width, w) * (len(cur) + 1) > COLUMNS or len(cur) >= 128):
                out.append(cur)
                cur, width = [], 0
            cur.append(p)
            width = max(width, w)
        out.append(cur)
    rng.shuffle(out)
    return out


def evaluate(model, chars, lines, limit=None):
    """(character error rate, share of lines read perfectly)"""
    if limit and limit < len(lines):  # spread out, because datasets are often sorted
        lines = lines.pick(np.linspace(0, len(lines) - 1, limit).astype(int))
    wrong = misreads(model, chars, lines)
    return {"error": sum(wrong) / max(1, sum(map(len, lines.texts))), "perfect": wrong.count(0) / max(1, len(wrong))}


@torch.no_grad()
def misreads(model, chars, lines):
    """How many characters the model gets wrong on each line"""
    model.eval()
    out = [0] * len(lines)
    order = np.argsort(lines.widths, kind="stable")
    for s in range(0, len(order), 32):
        idx = order[s:s + 32]
        for i, (text, _) in zip(idx, decode(model(to_batch([lines[i] for i in idx])), chars)):
            out[i] = edit_distance(flip(text).strip(), lines.texts[i])
    return out


class Average:
    """A slowly moving average of the weights. It reads better than the latest weights alone."""

    def __init__(self, model):
        self.model = copy.deepcopy(model).eval()
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        keep = min(0.999, self.steps / (self.steps + 10))
        pairs = list(zip(self.model.state_dict().values(), model.state_dict().values()))
        moving = [(a, b) for a, b in pairs if a.is_floating_point()]
        torch._foreach_lerp_([a for a, _ in moving], [b for _, b in moving], 1 - keep)
        for a, b in pairs:
            if not a.is_floating_point():
                a.copy_(b)


def fit(model, chars, sources, passes, lr, real=(), on_pass=None, resume_key=None, seed=0):
    """Train and return the averaged model.

    `real` holds the positions of sources with real samples, which get extra variation.
    With `resume_key`, progress is saved regularly and an earlier run with the same key continues.
    """
    ids = {c: i + 1 for i, c in enumerate(chars)}
    plan = lambda n: batches(sources, np.random.default_rng([seed, n]))
    per_pass = len(plan(0))
    total = int(per_pass * passes * 1.02) + 10
    decay = [p for p in model.parameters() if p.ndim > 1]
    other = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.02}, {"params": other, "weight_decay": 0}], lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=total, pct_start=0.12, div_factor=20, final_div_factor=200)
    average = Average(model)
    first_pass = first_batch = step = 0
    if resume_key and CHECKPOINT.exists():
        saved = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
        if saved["key"] == resume_key and saved["per_pass"] == per_pass:
            model.load_state_dict(saved["model"])
            average.model.load_state_dict(saved["average"])
            opt.load_state_dict(saved["opt"])
            sched.load_state_dict(saved["sched"])
            first_pass, first_batch, step, average.steps = saved["pass"], saved["batch"], saved["step"], saved["average_steps"]
            print(f"Continuing where the last run stopped ({step / (per_pass * passes):.0%} done).", flush=True)
        else:
            print("The saved progress belongs to a different setup, so training starts from zero.", flush=True)
        del saved

    def keep_place(n, k):
        if resume_key:
            tmp = CHECKPOINT.with_suffix(".tmp")
            torch.save({"key": resume_key, "per_pass": per_pass, "model": model.state_dict(), "average": average.model.state_dict(),
                        "average_steps": average.steps, "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "pass": n, "batch": k, "step": step}, tmp)
            tmp.replace(CHECKPOINT)

    def make(job):
        k, batch = job
        images = [wobble(sources[j][0][i]) if j in real else sources[j][0][i] for j, i in batch]
        labels = [[ids[c] for c in flip(sources[j][0].texts[i]) if c in ids] for j, i in batch]
        return k, stack(images).pin_memory() if DEVICE == "cuda" else stack(images), [im.shape[1] for im in images], labels

    t0, saved_at, done_before, avg = time.time(), time.time(), step, None
    for n in range(first_pass, passes):
        model.train()
        jobs = list(enumerate(plan(n)))[first_batch if n == first_pass else 0:]
        for k, x, widths, labels in ahead(make, jobs):
            full = x.shape[3]
            x = augment(x.to(DEVICE, non_blocking=True).float() / 255)
            ratio = x.shape[3] / full
            logp = model(x).float().log_softmax(1).permute(2, 0, 1)
            frames = torch.tensor([min(logp.shape[0], math.ceil(w * ratio / 4) + 1) for w in widths])
            loss = F.ctc_loss(logp, torch.tensor([c for l in labels for c in l]), frames,
                              torch.tensor([len(l) for l in labels]), zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            if step < total - 2:
                sched.step()
            average.update(model)
            step += 1
            if step % 25 == 0:
                v = loss.item()
                if not math.isfinite(v):
                    raise RuntimeError("Training became unstable (loss is not a number).")
                avg = v if avg is None else avg * 0.8 + v * 0.2
                left = (time.time() - t0) / (step - done_before) * max(0, per_pass * passes - step)
                report("Training", min(0.99, step / (per_pass * passes)), loss=round(avg, 4), left=round(left))
                if step % 250 == 0:
                    print(f"pass {n + 1}/{passes}  {step / (per_pass * passes):5.1%} done  loss {avg:.3f}  "
                          f"about {left / 60:.0f} min left", flush=True)
                if time.time() - saved_at > SAVE_EVERY:
                    keep_place(n, k + 1)
                    saved_at = time.time()
        if on_pass:
            on_pass(n, average.model)
        keep_place(n + 1, 0)
        saved_at = time.time()
    return average.model


def label(name):
    return "Your new data" if name == "mine" else data.SOURCES[name][0]


def scratch(args):
    print("Getting the data ready", flush=True)
    data.prepare(lambda stage, f: report(stage, f))
    names = [n for n in data.SOURCES if data.ready(n) and data.ready(n, "train")]
    sources, tests = [], {}
    for n in names:
        lines = data.load(n, "train")
        sources.append((lines, max(64, int(data.SOURCES[n][1] * args.size))))
        tests[n] = data.load(n, "test")
        print(f"  {label(n)}: {len(lines):,} lines", flush=True)
    real = {i for i, n in enumerate(names) if data.SOURCES[n][3]}
    if args.restart:
        CHECKPOINT.unlink(missing_ok=True)
    chars = BASE_CHARS
    torch.manual_seed(0)
    model = LineCNN(len(chars)).to(DEVICE)
    finished = DATA_HOME / "new_model.pt"

    def on_pass(n, best):
        report(f"Checking pass {n + 1}", min(0.99, (n + 1) / args.passes))
        scores = {k: evaluate(best, chars, t, 1500) for k, t in tests.items()}
        print(f"\n  After pass {n + 1} of {args.passes}, characters read wrong on test lines:", flush=True)
        for k, v in scores.items():
            print(f"    {label(k):42} {v['error']:7.2%}", flush=True)
        print(flush=True)
        save_model(finished, best, chars, {"scores": scores, "trained": time.strftime("%Y-%m-%d %H:%M"), "passes": n + 1, "taught": 0})

    key = json.dumps([data.VERSION, SHAPE, chars, names, args.passes, args.size, args.lr], ensure_ascii=False)
    fit(model, chars, sources, args.passes, args.lr, real, on_pass, resume_key=key)
    if MODEL_FILE.exists():
        shutil.copyfile(MODEL_FILE, PREVIOUS_MODEL_FILE)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    shutil.copyfile(finished, MODEL_FILE.with_suffix(".new"))
    os.replace(MODEL_FILE.with_suffix(".new"), MODEL_FILE)
    finished.unlink()
    CHECKPOINT.unlink(missing_ok=True)
    print("Finished. The website now uses the new model.", flush=True)
    report("Finished", 1, "done", kept=True, message="The model was trained on every dataset and is now in use.")


def update(args):
    """Teach the current model only what is new, mixed with a little of what it already knows.

    Without the old lines a neural network quickly forgets them, but a small share is enough.
    """
    report("Loading your data", 0)
    model, chars, info = load_model(MODEL_FILE, DEVICE)
    if model.shape["height"] != HEIGHT:
        raise RuntimeError("The current model is an older kind that can't be taught any more. Run train_from_scratch.bat once first.")
    learned = set(info.get("learned", []))
    fresh, known, exam, count = [], [], [], 0
    for _, lines, keys in mydata.groups():
        new = [i for i, k in enumerate(keys) if k not in learned]
        # Hold back a tenth, so the before/after score is measured on pictures the model did not study.
        held = [i for i in new if int(keys[i], 16) % 10 == 0]
        if len(held) < 5:
            held = []
        study = sorted(set(new) - set(held))
        old = [i for i, k in enumerate(keys) if k in learned and int(k, 16) % 10]
        count += len(new)
        if new:
            fresh.append(lines.pick(study))
            some = held or new
            exam.append((bool(held), lines.pick(some[::max(1, len(some) // 600)])))
        if old:
            known.append(lines.pick(old))
        learned.update(keys)
    if not count:
        raise RuntimeError("There is nothing new to learn. Add new data first.")
    print(f"Teaching the current model {count:,} new examples", flush=True)
    data.prepare(lambda stage, f: report(stage, f))
    held_back = any(h for h, _ in exam)
    exam = data.Lines.of([(x[i], x.texts[i]) for h, x in exam if h or not held_back for i in range(len(x))])

    names = [n for n in data.SOURCES if data.ready(n) and data.ready(n, "train")]
    tests = {"mine": exam, **{n: data.load(n, "test") for n in names}}
    check = lambda m: {n: evaluate(m, chars, lines, 3000 if n == "kaggle" else 600) for n, lines in tests.items()}
    report("Checking the current model", 0)
    before = check(model)
    study, old = mydata.plan(count)
    sources = [(x, math.ceil(study * args.size * len(x) / sum(map(len, fresh)))) for x in fresh]
    real = set(range(len(sources)))
    if known:  # what you taught it earlier
        sources += [(x, max(32, int(old * 0.25 * args.size * len(x) / sum(map(len, known))))) for x in known]
        real = set(range(len(sources)))
    share = sum(data.SOURCES[n][2] for n in names)
    for n in names:
        if data.SOURCES[n][3]:
            real.add(len(sources))
        sources.append((data.load(n, "train"), max(64, int(old * args.size * data.SOURCES[n][2] / share))))
    for m in model.modules():  # keep the image statistics learned from the big datasets
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            m.momentum = 0.02
    lr = args.lr if study < 10_000 else min(args.lr, 2e-4)  # many small steps for a lot of data
    model = fit(model, chars, sources, args.passes, lr, real, seed=int(time.time()))
    report("Checking the new model", 0.99)
    after = check(model)
    better = after["mine"]["error"] <= before["mine"]["error"] + 1e-9
    worse = [label(n) for n in names if after[n]["error"] > before[n]["error"] + (0.02 if data.SOURCES[n][3] else 0.01)]
    kept = better and not worse
    if kept:
        shutil.copyfile(MODEL_FILE, PREVIOUS_MODEL_FILE)
        save_model(MODEL_FILE, model, chars, {**info, "scores": {k: v for k, v in after.items() if k != "mine"}, "learned": sorted(learned),
                                              "trained": time.strftime("%Y-%m-%d %H:%M"), "taught": len(learned)})
    message = (f"The model learned {count:,} new {'example' if count == 1 else 'examples'} and is now in use." if kept else
               "The old model was kept, because the new one read your new data worse." if not better else
               "The old model was kept, because the new one got worse at: " + ", ".join(worse) + ".")
    rows = [{"name": label(k), "before": before[k]["error"], "after": after[k]["error"]} for k in tests]
    print(f"\n  {'Characters read wrong':42}  before    after")
    for r in rows:
        print(f"  {r['name']:42} {r['before']:7.2%}  {r['after']:7.2%}")
    print(f"\n{message}", flush=True)
    report("Finished", 1, "done", kept=kept, message=message, rows=rows, held_back=held_back)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scratch", action="store_true", help="start from random weights")
    p.add_argument("--restart", action="store_true", help="ignore saved progress of an unfinished --scratch run")
    p.add_argument("--size", type=float, default=1.0, help="how much data per pass, 1 = normal")
    p.add_argument("--passes", type=int)
    p.add_argument("--lr", type=float)
    args = p.parse_args()
    args.scratch = args.scratch or not MODEL_FILE.exists()
    args.passes = args.passes or (12 if args.scratch else 1)
    args.lr = args.lr or (2e-3 if args.scratch else 3e-4)
    print("Training on", torch.cuda.get_device_name() if DEVICE == "cuda" else "the CPU (slow)", flush=True)
    args.lock = only_one()  # held until this program ends
    try:
        scratch(args) if args.scratch else update(args)
    except KeyboardInterrupt:
        report("Stopped", 0, "failed", message="Training was paused." if args.scratch else "Training was stopped.")
        print("\nPaused. Run it again to continue." if args.scratch else "\nStopped.")
    except Exception as e:
        out_of_memory = isinstance(e, torch.cuda.OutOfMemoryError)
        report("Stopped", 0, "failed", message="The graphics card ran out of memory. Close games and other heavy programs, then try again."
               if out_of_memory else str(e) or type(e).__name__)
        raise


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
