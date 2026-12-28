"""Retrain from scratch on the training slab. Reproducible epoch boundaries."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from model import GaussianDiffusion3D, Unet3D
from protocol import SCALE, SEED, coords, crop, interp, stable_seed, wells


def make_model(lam, device="cuda"):
    net = Unet3D(dim=32, dim_mults=(1, 2, 4, 8), channels=2, out_dim=2)
    return GaussianDiffusion3D(net, spectral_loss_weight=lam).to(device)


def inputs(raw, bank, batch, idx, turns=None):
    # Interpolate four vertical profiles in each horizontal plane.
    pos, w, d = bank
    x = raw[batch].view(len(batch), 64, 1024)
    if turns is not None:
        x = x.gather(2, turns[:, None, :].expand(-1, 64, 1024))
    obs = x.gather(2, pos[idx][:, None, :].expand(-1, 64, 4))
    cond = torch.bmm(obs, w[idx])
    dm = d[idx].reshape(-1, 1, 1, 32, 32).expand(-1, 1, 32, -1, -1)
    return x.reshape(-1, 2, 32, 32, 32), cond.reshape(-1, 2, 32, 32, 32), dm


def cuda(a):
    return torch.from_numpy(a).cuda()


def save(path, info):
    tmp = path.with_suffix(".partial")
    torch.save(info, tmp)
    os.replace(tmp, path)


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    out = a.root / "models" / a.tag
    out.mkdir(exist_ok=True, parents=True)
    source = np.load("volume.npz")["data"]
    sig = hashlib.sha256(source.tobytes()).hexdigest()
    manifest = json.loads((a.root / "manifest.json").read_text())
    assert sig == manifest["source_sha256"] and manifest["voxel_overlap"] == 0
    spec = dict(
        lam=a.lam,
        seed=SEED,
        source=sig,
        train_split=manifest["ranges"],
        batch=a.batch,
        steps=a.steps,
        lr=1e-4,
        dim=32,
        epochs=a.epochs,
        torch=str(torch.__version__),
        model_sha256=hashlib.sha256(
            Path(sys.modules[Unet3D.__module__].__file__).read_bytes()
        ).hexdigest(),
        train_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256(
            Path(__file__).with_name("protocol.py").read_bytes()
        ).hexdigest(),
    )
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != spec:
        raise ValueError("Refusing to mix incompatible runs")
    config.write_text(json.dumps(spec, indent=2))
    print("configuration", spec, "device", torch.cuda.get_device_name(), flush=True)
    net = make_model(a.lam)
    opt = torch.optim.AdamW(net.parameters(), lr=spec["lr"], fused=True)
    best = float("inf")
    start = 1
    if (out / "latest.pt").is_file():
        state = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        assert state["spec"] == spec
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        start = state["epoch"] + 1
        best = state["best"]
        del state
    tr = coords("train")
    va = coords("val")
    raw = source / SCALE * 2 - 1
    del source
    with np.load(a.root / "train_conditions.npz") as bk:
        tb = tuple(cuda(bk[k]) for k in ("idx", "w", "dm"))
    vb = tuple(
        cuda(np.stack(assets))
        for assets in zip(*(interp(wells(stable_seed(k, 1))) for k in va))
    )
    Xt = cuda(np.stack([crop(raw, k) for k in tr]))
    Xv = cuda(np.stack([crop(raw, k) for k in va]))
    rot = cuda(
        np.stack(
            [np.rot90(np.arange(1024).reshape(32, 32), r).flatten() for r in range(4)]
        )
    )
    vix = torch.arange(len(va), device="cuda")
    n = len(tr)
    print("ready", n, len(va), "bank", len(tb[0]), "start", start, flush=True)
    for epoch in range(start, a.epochs + 1):
        t = time.monotonic()
        torch.manual_seed(SEED + epoch)
        shuffle = torch.randperm(n, device="cuda")
        ii = torch.randint(len(tb[0]), (n,), device="cuda")
        rotations = rot[torch.randint(4, (n,), device="cuda")]
        net.train()
        total = 0.0
        seen = 0
        for j, b in enumerate(shuffle.split(a.batch)):
            sl = slice(j * a.batch, (j + 1) * a.batch)
            x, c, d = inputs(Xt, tb, b, ii[sl], rotations[sl])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net(x, x_cond=c, distance_map=d)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total = total + loss.detach() * len(b)
            seen += len(b)
            if (epoch == start and j in (0, 4, 19)) or (j + 1) % 50 == 0:
                print(
                    f"epoch={epoch} step={j + 1} training={float(total) / seen:.6f} elapsed={time.monotonic() - t:.1f}s peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB",
                    flush=True,
                )
            if a.steps and j + 1 >= a.steps:
                break
        net.eval()
        torch.manual_seed(SEED + 600000)
        val = 0.0
        nv = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in vix.split(a.batch):
                x, c, d = inputs(Xv, vb, b, b)
                val = val + net(x, x_cond=c, distance_map=d) * len(b)
                nv += len(b)
                if a.steps:
                    break
        vl = float(val) / nv
        if not math.isfinite(vl):
            raise RuntimeError("invalid validation loss")
        row = dict(
            epoch=epoch,
            train=float(total) / seen,
            val=vl,
            best=min(best, vl),
            seconds=round(time.monotonic() - t, 2),
            train_cases=seen,
            val_cases=nv,
        )
        print("EPOCH", row, flush=True)
        if vl < best:
            best = vl
            save(
                out / "best.pt",
                dict(spec=spec, epoch=epoch, net=net.state_dict(), val=vl),
            )
        if epoch % 4 == 0 or epoch == a.epochs:
            save(
                out / "latest.pt",
                dict(
                    spec=spec,
                    epoch=epoch,
                    net=net.state_dict(),
                    optimizer=opt.state_dict(),
                    best=best,
                ),
            )
        (out / f"e{epoch:03d}.json").write_text(json.dumps(row))
    (out / "done.json").write_text(json.dumps(dict(best=best, epochs=a.epochs)))
    print("TRAIN_DONE", a.tag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--tag", required=True)
    p.add_argument("--lam", type=float, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--steps", type=int, default=0, help="smoke only, truncate each epoch"
    )
    run(p.parse_args())
