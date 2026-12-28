"""Spaced ancestral DDPM with a fixed 4-column conditioning mask per SPE10 case."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from protocol import SCALE, atomic_npz, interp, stable_seed
from train import make_model


def schedule(alpha_bar, steps):
    # t is a 0-based index of a noisy state. -1 denotes clean data.
    if steps < 1 or steps > len(alpha_bar):
        raise ValueError("Invalid number of reverse steps")
    idx = np.linspace(-1, len(alpha_bar) - 1, steps + 1).round().astype(int)[::-1]
    assert len(set(idx)) == steps + 1
    for t, s in zip(idx[:-1], idx[1:]):
        at = float(alpha_bar[t])
        a_s = 1.0 if s == -1 else float(alpha_bar[s])
        assert 0 < at < a_s <= 1.0
        # q(x_s | x_t, x_0) for cumulative alphas at two arbitrary noise levels.
        beta = 1 - at / a_s
        base = beta * a_s**0.5 / (1 - at)
        old = (at / a_s) ** 0.5 * (1 - a_s) / (1 - at)
        std = (beta * (1 - a_s) / (1 - at)) ** 0.5
        yield int(t), int(s), base, old, std, a_s**0.5, (1 - a_s) ** 0.5


def prepare_one(path):
    with np.load(path) as src:
        pts = src["wells"]
        idx, weights, dm = interp(pts)
        obs = src["field"][0].reshape(2, 32, 1024)[:, :, idx].copy()
        # All property values off the observed columns are discarded here.
        seed = stable_seed(src["origin"], 7)
    c = (obs / SCALE.reshape(2, 1, 1) * 2 - 1).reshape(64, 4) @ weights
    return pts, idx, obs, c.reshape(2, 32, 32, 32), dm.reshape(1, 1, 32, 32), seed


@torch.inference_mode()
def generate(net, items, steps, reps):
    device = net.alphas_cumprod.device

    def tensor(data):
        return torch.from_numpy(data).to(device)

    cond = tensor(np.stack([i[3] for i in items])).repeat_interleave(reps, 0)
    dm = (
        tensor(np.stack([i[4] for i in items]))
        .expand(-1, 1, 32, 32, 32)
        .repeat_interleave(reps, 0)
    )
    mask = dm == 1
    assert int(mask.sum()) == 128 * len(items) * reps
    # Per-case streams keep all lambda variants paired, including across restarts.
    rngs = [torch.Generator(device=device).manual_seed(i[5]) for i in items]

    def normals():
        return torch.cat(
            [
                torch.randn((reps, 2, 32, 32, 32), device=device, generator=g)
                for g in rngs
            ]
        )

    x = normals()
    count = 0
    coeffs = list(schedule(net.alphas_cumprod.cpu().numpy(), steps))
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        for t, s, a, b, std, u, v in coeffs:
            ti = torch.full((x.size(0),), t, device=device, dtype=torch.long)
            pred = net.clean_estimate(x, ti, cond, dm)
            count += 1
            if s < 0:
                x = torch.where(mask, cond, pred)
            else:
                noise = normals()
                x = torch.where(
                    mask, cond * u + noise * v, a * pred + b * x + std * noise
                )
    assert count == steps and torch.equal(x[mask.expand_as(x)], cond[mask.expand_as(x)])
    samples = (
        (x.cpu().numpy().reshape(len(items), reps, 2, 32, 32, 32) + 1) * 0.5 * SCALE
    )
    for data, item in zip(samples, items):
        _, idx, obs, *_ = item
        flat = data.reshape(reps, 2, 32, -1)
        err = np.max(np.abs(flat[:, :, :, idx] - obs[None]))
        if not np.isfinite(data).all() or err > 2e-6:
            raise ValueError(f"invalid sample, maximum well error {err}")
        flat[:, :, :, idx] = obs
        if reps > 1 and np.array_equal(data[0], data[1]):
            raise ValueError("ensemble collapse")
    return samples, count


def run(args):
    torch.set_num_threads(1)
    if args.reps is None:
        args.reps = 20 if args.split == "uq20" else 5
    if args.cases_per_batch is None:
        args.cases_per_batch = 2 if args.split == "uq20" else 6
    root = args.root
    model = root / "models" / args.tag
    checkpoint = model / "best.pt"
    if not (model / "done.json").exists():
        raise ValueError("training unfinished")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["spec"]["steps"] and not args.smoke:
        raise ValueError("smoke model is not for analysis")
    config = dict(
        tag=args.tag,
        epoch=state["epoch"],
        lam=state["spec"]["lam"],
        steps=args.steps,
        reps=args.reps,
        checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        sampler=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    print("sample config", config, flush=True)
    net = make_model(config["lam"])
    net.load_state_dict(state["net"])
    net.eval()
    del state
    manifest = json.loads((root / "manifest.json").read_text())
    src = root / args.split / "gt"
    if args.smoke:
        out = root / "smoke" / args.tag
    else:
        out = root / args.split / args.tag
    out.mkdir(parents=True, exist_ok=True)
    first = manifest[
        "flow_cases" if args.split in ("test", "uq20") else "validation_cases"
    ]
    keys = first + sorted(set(f.stem for f in src.glob("*.npz")) - set(first))
    if args.limit:
        keys = keys[: args.limit]
    todo = []
    for key in keys:
        path = out / (key + ".npz")
        if path.is_file():
            with np.load(path) as f:
                assert json.loads(str(f["config"])) == config, str(path)
                assert f["field"].shape == (args.reps, 2, 32, 32, 32)
        else:
            todo.append(key)
    print("new cases", len(todo), "total", len(keys), flush=True)
    for n in range(0, len(todo), args.cases_per_batch):
        t = time.monotonic()
        batch = todo[n : n + args.cases_per_batch]
        items = [prepare_one(src / (k + ".npz")) for k in batch]
        if args.split == "uq20":
            # New streams for the independent 20-member calibration experiment.
            items = [(*item[:-1], item[-1] + 50_000_000) for item in items]
        data, count = generate(net, items, args.steps, args.reps)
        for k, f, item in zip(batch, data, items):
            atomic_npz(
                out / (k + ".npz"),
                field=f,
                wells=item[0],
                noise_seed=item[-1],
                config=json.dumps(config),
                steps=count,
            )
        print(
            f"{n + len(batch)}/{len(todo)} cases {time.monotonic() - t:.2f}s steps={count} peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB last={batch[-1]}",
            flush=True,
        )
    print("SAMPLE_DONE", len(keys), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--tag", required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--reps", type=int)
    p.add_argument("--cases-per-batch", type=int)
    p.add_argument("--split", choices=["test", "val24", "uq20"], default="test")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit", type=int)
    run(p.parse_args())
