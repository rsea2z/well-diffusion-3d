"""Check the 624 waterflood records and reproduce Tables 5 and 6 using NumPy."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

BASE = Path(".")


def rows(name):
    with (BASE / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def score(a, truth):
    """Empirical CRPS by sorting the M members. Axes are case, member, variable, day."""
    m = a.shape[1]
    weights = (2 * np.arange(1, m + 1) - m - 1) / m**2
    dispersion = np.einsum("cmvd,m->cvd", np.sort(a, axis=1), weights)
    c = abs(a - truth).mean(axis=1) - dispersion
    bt = a[:, :, 2] >= 0.01
    assert bt.any(axis=-1).all()
    days = bt.argmax(axis=-1) + 1
    ref_day = (truth[:, :, 2] >= 0.01).argmax(axis=-1) + 1
    return np.column_stack(
        [
            c[:, 0].mean(1),
            c[:, 1, -1],
            c[:, 2].mean(1),
            abs(days - ref_day).mean(1),
            days.mean(1),
            a[:, :, 1, -1].mean(1),
            100 * a[:, :, 2].mean((1, 2)),
            c[:, 1].mean(1),
        ]
    )


def check(a, b):
    np.testing.assert_allclose(a, np.array(b, dtype=float), atol=1e-7, rtol=1e-10)


def main():
    flow = np.load(BASE / "daily.npz", allow_pickle=False)
    methods = ["gt", "ok", "crf", "sgs", "ddpm_f0", "ddpm_f005", "ddpm_f01", "ddpm_f1"]
    shifts = ["shift" + str(i) for i in range(1, 5)]
    cases = list(flow["cases"])
    assert len(set(cases)) == 12
    assert sum(flow[m].shape[0] * flow[m].shape[1] for m in methods + shifts) == 624
    truth = flow["gt"]
    reports = {(r["case"], r["method"]): r for r in rows("waterflood.csv")}
    assert len(reports) == 96
    scores = {}
    print("Method      pressure (psi), oil (STB), water cut (pp), breakthrough MAE (d)")
    for m in methods + shifts:
        a = flow[m]
        assert a.shape == (12, 1 if m in ("gt", "ok") else 5, 3, 365)
        assert np.isfinite(a).all()
        scores[m] = score(a, truth)
        if m in methods:
            cols = ["FPR_crps", "FOPT_crps", "FWCT_crps", "bt_abs_days"]
            check(
                scores[m][:, :4],
                [[reports[case, m][key] for key in cols] for case in cases],
            )
            print(
                "{:12}".format(m), (scores[m][:, :4].mean(0) * [1, 1, 100, 1]).round(4)
            )
    orig = scores["ddpm_f005"]
    shifted = np.mean([scores[m] for m in shifts], axis=0)
    # Element (i, j) of the pairing matrix comes from offset (j-i) modulo 5.
    stack = np.stack([flow[m] for m in ["ddpm_f005"] + shifts], axis=0)
    idx = np.arange(5)
    alt = []
    for perm in itertools.permutations(idx):
        if (perm == idx).any():
            continue
        cube = np.stack([stack[(j - i) % 5, :, i] for i, j in enumerate(perm)], axis=1)
        alt.append(score(cube, truth))
    assert len(alt) == 44
    exhaustive = np.mean(alt, axis=0)
    effects = rows("effects_by_case.csv")
    assert [r["case"] for r in effects] == cases
    keys = [
        "FPR",
        "FOPT",
        "FWCT",
        "bt_mae_days",
        "bt_days",
        "oil_stb",
        "cut_pp",
        "daily_oil_crps_stb",
    ]
    for prefix, values in [
        ("original", orig),
        ("shifted", shifted),
        ("change", shifted - orig),
        ("all44", exhaustive),
    ]:
        check(values, [[r[prefix + "_" + key] for key in keys] for r in effects])
    for i, r in enumerate(rows("leave_one_out_pct.csv")):
        assert effects[i]["label"] == r["omitted"]
        keep = np.arange(len(cases)) != i
        check(
            100 * (1 - orig[keep, :3].mean(0) / shifted[keep, :3].mean(0)),
            [r[key] for key in keys[:3]],
        )
    for row in rows("formation_effects.csv"):
        keep = [row["zone"] in ("all", r["zone"]) for r in effects]
        check(
            (shifted - orig)[keep, :3].mean(0), [row["change_" + k] for k in keys[:3]]
        )
        for k in [
            "phi_reference",
            "phi_original",
            "phi_shifted",
            "phi_offwell",
            "phi_reference_offwell",
        ]:
            check(
                np.mean([float(r[k]) for r, use in zip(effects, keep) if use]), row[k]
            )
    print(
        "Lower original CRPS counts for pressure, oil and water cut:",
        (orig[:, :3] < shifted[:, :3]).sum(axis=0),
    )
    print(
        "Shifted minus original mean breakthrough (days), oil (STB), cut (pp):",
        (shifted - orig)[:, 4:7].mean(axis=0).round(4),
    )
    print("Passed checks on 624 runs, four shifts and all 44 derangements.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "supplement",
        type=Path,
        help="Directory containing the extracted numerical supplement",
    )
    BASE = parser.parse_args().supplement
    main()
