"""Post hoc sensitivity of physical responses and scores to field pairing.

Run in the directory containing runs/. This script only needs the saved daily
responses, the preselected scenario list and the audited pair scores. Each
nonzero cyclic shift supplies predictions for five of the 20 off-diagonal
pairs. Rearranging those predictions allows all 44 derangements to be scored
without pooling ensemble members or running new simulations.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("runs")
OUT = ROOT / "pairing"
KEYS = ["FPR", "FOPT", "FWCT"]
M = 5
INDEX = np.arange(M)
SHIFTS = [(INDEX + i) % M for i in range(M)]
DERANGEMENTS = [p for p in itertools.permutations(INDEX) if np.all(INDEX != p)]
assert len(DERANGEMENTS) == 44


def read(source, method, case, i):
    path = ROOT / source / "runs" / method / case / f"r{i}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert (record["case"], record["method"], record["realization"]) == (
        case,
        method,
        i,
    )
    assert record["curves"]["TIME"] == list(range(1, 366))
    curves = np.array([record["curves"][key] for key in KEYS], dtype=float)
    assert curves.shape == (3, 365) and np.isfinite(curves).all()
    return curves


def summarize(a, gt):
    # a indexes members, responses and days
    delta = abs(a - gt).mean(0) - 0.5 * abs(a[:, None] - a[None, :]).mean((0, 1))
    hits = a[:, 2] >= 0.01
    assert hits.any(1).all() and (gt[2] >= 0.01).any()
    bt = np.argmax(hits, axis=1) + 1
    ref_day = np.argmax(gt[2] >= 0.01) + 1
    return dict(
        FPR=delta[0].mean(),
        FOPT=delta[1, -1],
        FWCT=delta[2].mean(),
        daily_oil_crps_stb=delta[1].mean(),
        bt_mae_days=abs(bt - ref_day).mean(),
        bt_days=bt.mean(),
        oil_stb=a[:, 1, -1].mean(),
        cut_pp=100 * a[:, 2].mean(),
        oil_bias_stb=a[:, 1, -1].mean() - gt[1, -1],
        cut_bias_pp=100 * (a[:, 2].mean() - gt[2].mean()),
    )


def upper_tail(case):
    # Rows index porosity members, columns index permeability masks. Every
    # mask is evaluated against the same five porosity fields, off wells only.
    with np.load(ROOT / "test" / "ddpm_f005" / f"{case}.npz", allow_pickle=False) as a:
        w = a["wells"]
        fields = a["field"].astype(float)
    with np.load(ROOT / "test" / "gt" / f"{case}.npz", allow_pickle=False) as a:
        assert np.array_equal(w, a["wells"])
        ref = a["field"][0].astype(float)
    off = np.ones(ref.shape[1:], dtype=bool)
    off[:, w[:, 1], w[:, 0]] = False
    assert off.sum() == 32**3 - 128
    phi, k = fields[:, :, off].transpose(1, 0, 2)
    high = k > np.quantile(k, 0.9, axis=1)[:, None]
    p_ref, k_ref = ref[:, off]
    high_ref = k_ref > np.quantile(k_ref, 0.9)
    assert np.all(high.sum(1) == 3264) and high_ref.sum() == 3264
    matrix = (phi @ high.T) / high.sum(1)
    original = matrix.diagonal()
    exchanged = (matrix.sum(0) - original) / (M - 1)
    return dict(
        phi_reference=p_ref[high_ref].mean(),
        phi_original=original.mean(),
        phi_shifted=exchanged.mean(),
        phi_offwell=phi.mean(),
        phi_reference_offwell=p_ref.mean(),
        lower_exchanges=int(
            ((matrix < original[None, :]) & ~np.eye(M, dtype=bool)).sum()
        ),
        phi_decreases=int((exchanged < original).sum()),
    )


def main():
    cases = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))[
        "flow_cases"
    ]
    ctl = pd.read_csv(OUT / "control.csv").set_index(["case", "offset"])
    assert (
        len(set(cases)) == len(cases) == 12 and len(ctl) == 60 and ctl.index.is_unique
    )
    data = []
    checks = []
    for k, case in enumerate(cases):
        zone = ctl.loc[(case, 0), "zone"]
        assert zone == ["tarbert", "mixed", "ness"][k // 4]
        name = "TMN"[k // 4] + str(1 + k % 4)
        gt = read("flow_gt", "gt", case, 0)
        cube = np.full((M, M, 3, 365), np.nan)
        for s, perm in enumerate(SHIFTS):
            folder, method = (
                ("pairing", f"shift{s}") if s else ("flow_ddpm_f005", "ddpm_f005")
            )
            for i, j in enumerate(perm):
                cube[i, j] = read(folder, method, case, i)
        assert np.isfinite(cube).all()
        cyclic = pd.DataFrame([summarize(cube[INDEX, p], gt) for p in SHIFTS])
        control = ctl.loc[case].sort_index()
        np.testing.assert_allclose(cyclic[KEYS], control[KEYS], rtol=0, atol=1e-8)
        checks.append(abs(cyclic[KEYS] - control[KEYS]).to_numpy().max())
        deranged = pd.DataFrame([summarize(cube[INDEX, p], gt) for p in DERANGEMENTS])
        original = cyclic.iloc[0]
        shifted = cyclic.iloc[1:].mean()
        all44 = deranged.mean()
        # Raw mean responses only depend on how often each pair occurs.
        simple = ["bt_days", "oil_stb", "cut_pp", "bt_mae_days"]
        np.testing.assert_allclose(shifted[simple], all44[simple], atol=1e-9, rtol=0)
        row = dict(label=name, case=case, zone=zone, **upper_tail(case))
        for tag, values in [
            ("original", original),
            ("shifted", shifted),
            ("change", shifted - original),
            ("all44", all44),
        ]:
            row.update({tag + "_" + key: val for key, val in values.items()})
        data.append(row)
    df = pd.DataFrame(data)
    groups = [("all", df), *df.groupby("zone", sort=False)]
    summary = []
    for zone, group in groups:
        for metric in [
            *KEYS,
            "daily_oil_crps_stb",
            "bt_mae_days",
            "bt_days",
            "oil_stb",
            "cut_pp",
            "oil_bias_stb",
            "cut_bias_pp",
        ]:
            a = group["original_" + metric]
            b = group["shifted_" + metric]
            c = group["all44_" + metric]
            score = metric in KEYS + ["daily_oil_crps_stb", "bt_mae_days"]
            summary.append(
                dict(
                    zone=zone,
                    metric=metric,
                    n=len(group),
                    original=a.mean(),
                    shifted=b.mean(),
                    change=b.mean() - a.mean(),
                    all44=c.mean(),
                    original_lower=int((a < b).sum()),
                    reduction_pct=100 * (1 - a.mean() / b.mean()) if score else None,
                )
            )
    sums = pd.DataFrame(summary)
    loo = []
    for i, label in enumerate(df.label):
        rest = df.drop(index=i)
        loo.append(
            dict(
                omitted=label,
                **{
                    key: 100
                    * (
                        1
                        - rest["original_" + key].mean() / rest["shifted_" + key].mean()
                    )
                    for key in KEYS
                },
            )
        )
    loo = pd.DataFrame(loo)
    df.to_csv(OUT / "effects_by_case.csv", index=False)
    formation = df.groupby("zone", sort=False).mean(numeric_only=True)
    formation.loc["all"] = df.mean(numeric_only=True)
    formation = formation[
        [
            "phi_reference",
            "phi_original",
            "phi_shifted",
            "phi_offwell",
            "phi_reference_offwell",
            "change_FPR",
            "change_FOPT",
            "change_FWCT",
        ]
    ]
    formation.to_csv(OUT / "formation_effects.csv")
    print(formation.to_string())
    print(
        "Permeability masks with a lower mean porosity after exchange:",
        df.phi_decreases.sum(),
        "of",
        M * len(cases),
    )
    print(
        "Lower porosity in the high-permeability mask for individual exchanges:",
        df.lower_exchanges.sum(),
        "of",
        M * (M - 1) * len(cases),
    )
    sums.to_csv(OUT / "effects_summary.csv", index=False)
    loo.to_csv(OUT / "leave_one_out_pct.csv", index=False)
    print("Largest absolute deviation from archived scores:", max(checks))
    print(sums.round(5).to_string(index=False))
    print(loo.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
