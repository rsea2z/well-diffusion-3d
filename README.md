# Joint 3D reservoir simulation from four wells

Reproduction code for *Generating 3D porosity and permeability fields from sparse wells with conditional diffusion*.

Four vertical wells constrain a 32 × 32 × 32 window of SPE10 Model 2. The network generates porosity and log permeability together. Each draw preserves the measured columns exactly. Between wells, different rock arrangements can explain the same logs. The evaluation asks whether an ensemble preserves spatial continuity, the association between properties and the range of waterflood responses.

| Goal | What you need | Entry point |
| --- | --- | --- |
| Check the waterflood scores in Tables 5 and 6 | NumPy and the paper's numerical supplement | `check_flow.py` |
| Test the implementation on synthetic inputs | Python dependencies and CPU | `python -m unittest discover -p '*_test.py'` |
| Reproduce the geological experiments | Public SPE10 files and a CUDA GPU with bfloat16 support | Steps 1–3 |
| Run the waterfloods and property exchanges | Completed geological experiments and OPM Flow | Step 4 |

The repository contains source code, tests and setup instructions. Obtain SPE10 and the numerical supplement separately. Training starts from random weights.

## Quick check of the published numerical supplement

Unzip `SPE10_supplement.zip` from the article's supplementary material. Pass the folder containing `daily.npz` and the accompanying CSV files. This path needs only Python and NumPy.

```bash
python check_flow.py path/to/extracted/supplement
```

This recomputes empirical continuous ranked probability scores (CRPS) and exchange effects from the 624 daily histories. The four cyclic exchanges also cover the combinations needed to score all 44 complete derangements of five members. Across the 12 scenarios, exchanged minus original responses average −2.33 days to breakthrough, −6,967 stock-tank barrels of year-end oil and +4.00 percentage points of water cut.

## 1. Set up and prepare the data

Run the examples in Bash from the repository root. Use a fresh directory per experiment and keep Python assertions enabled. The study used Python 3.10, PyTorch 2.7.0 with CUDA 12.6 and OPM Flow 2021.10. The other Python dependencies are pinned in [requirements.txt](requirements.txt).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -v -p '*_test.py'
```

The tests include a reduced-width CPU network, a backward pass, conditioning and sampling checks, geostatistical baselines, scoring and simulator file parsing. The live solver test runs when `flow` is found on PATH or `FLOW_BIN` is set.

Get the two input files from [OPM's SPE10 Model 2 archive](https://github.com/OPM/opm-data/tree/eaa2261683a97027e057c2bc49612ad1c86390b3/spe10model2). The following commands retrieve the exact revision used for the input check.

```bash
set -e
mkdir -p data
base=https://raw.githubusercontent.com/OPM/opm-data/eaa2261683a97027e057c2bc49612ad1c86390b3/spe10model2
for prop in PHI PERM; do
    file="SPE10MODEL2_${prop}.INC"
    curl -fL --retry 3 "$base/$file" -o "data/$file"
done
python protocol.py prepare
python protocol.py build
```

Alternatively, `python protocol.py prepare --phi data/spe_phi.dat --perm data/spe_perm.dat` accepts the original Case 2 ASCII files. For the recognized Case 2 porosity checksum, the reader reproduces the small replacements of zero values in the simulation deck, including its four exceptions. Run `python protocol.py build` after preparation.

The volume contains float32 arrays in channel, z, y, x order. The channels are porosity as a fraction and the natural logarithm of one plus horizontal permeability in mD. The study checksum for the uncompressed array is `73d280367a30cc425db0f7be36b329a940e48c93a34e10d84298bfc49b563879`. Floating-point math libraries can affect the last bits. Check file provenance and array order if the checksum differs.

The split along y precedes cropping. There are 3,248 training, 224 validation and 336 test windows, with no shared cells across splits. Windows within a split overlap. `runs/manifest.json` identifies the balanced 24-case validation set and 12 waterflood scenarios. `runs/train_conditions.npz` holds 8,192 four-well layouts with interpolation weights and proximity maps.

## 2. Train and sample

To check the GPU pipeline first, run one training update and a short sampling pass. The outputs use a separate tag.

```bash
python train.py --tag smoke --lam 0.05 --steps 1 --batch 2 --epochs 1
python sample.py --tag smoke --smoke --limit 1 --reps 2 --steps 5
```

For the full study, train each model for 40 epochs at batch size 32. The labels encode the coefficient of the Fourier amplitude loss. Each run saves the checkpoint with the lowest validation loss.

```bash
python train.py --tag ddpm_f1   --lam 1
python train.py --tag ddpm_f0   --lam 0
python train.py --tag ddpm_f01  --lam 0.1
python train.py --tag ddpm_f005 --lam 0.05
for tag in ddpm_f1 ddpm_f0 ddpm_f01 ddpm_f005; do
    python sample.py --tag "$tag" --split val24
done
python finalize.py --parts val24 --workers 4
```

Read `runs/scores_val24/selection.json` before using the test results. The prespecified setting was 1. The balanced score for marginal distributions and connectivity selected 0.05 in the study. The test comparison retains all four settings.

```bash
for tag in ddpm_f1 ddpm_f0 ddpm_f01 ddpm_f005; do
    python sample.py --tag "$tag" --split test
    python sample.py --tag "$tag" --split uq20
done
```

[model.py](model.py) learns a two-channel velocity from the noisy volume, two layerwise well interpolations and a proximity channel. [sample.py](sample.py) discards all unobserved property values before forming the guides. It uses 200 ancestral transitions on a 1,000-level schedule. Well values are replaced at the current noise level after each transition and restored exactly at the end.

The validation and test ensembles have five members. The larger ensemble uses 20 new draws on the 12 selected windows with a separate diffusion seed stream. Reduce `--cases-per-batch` for sampling on smaller GPUs. Training precision, batch size and hardware can affect results. The seeds and data split are fixed, but numerical agreement across devices is not guaranteed.

## 3. Compare geological properties

```bash
python baselines.py --fields runs/test --methods ok crf sgs --reps 5 --workers 4
python baselines.py --fields runs/uq20 --methods crf sgs --reps 20 --workers 2
python finalize.py --parts test uq20 ledger --workers 4
python directional.py --workers 4
python sensitivity.py --workers 4
```

The baselines fit the two properties separately using the same four wells. Ordinary kriging (`ok`) gives one deterministic field. GSTools conditional random fields (`crf`) and sequential Gaussian simulation (`sgs`) give ensembles. The stored field layout is `[member, channel, z, y, x]`, with well coordinates in `(x, y)` order.

| Output under `runs/` | Contents |
| --- | --- |
| `scores_test/` | Distributions, spatial structure, connectivity and held-out well scores |
| `scores_uq20/` | Larger-ensemble spread, coverage and CRPS |
| `directional/` and `sensitivity/` | Directional profiles, cross-property dependence and threshold sensitivity |
| `training.csv` and `task_audit.json` | Epoch histories and checks on sampling completeness, seeds and provenance |

## 4. Simulate waterfloods and exchange permeability

Install [OPM Flow](https://opm-project.org/) on Linux or WSL. Use the same executable for every run. Set `FLOW_BIN` if the executable is outside PATH. The following block computes 384 responses. It reuses the 12 reference simulations for every method. The merger checks duplicate references, well coordinates, deck hashes and daily time grids.

```bash
set -e
cases=$(python -c "import json; print(*json.load(open('runs/manifest.json'))['flow_cases'])")
python flow_bench.py --fields runs/test --methods gt --out runs/flow_gt --cases $cases --jobs 4
for tag in ok crf sgs ddpm_f0 ddpm_f005 ddpm_f01 ddpm_f1; do
    out="runs/flow_$tag"
    mkdir -p "$out/runs"
    cp -R runs/flow_gt/runs/gt "$out/runs/"
    python flow_bench.py --fields runs/test --methods "$tag" --out "$out" --cases $cases --jobs 4
done
python finalize.py --parts flow
```

The exchange experiment checks that the validation winner matches the study setting. The four nonzero cyclic shifts leave porosity fixed while moving entire permeability volumes among the five draws for the same wells. These 240 additional simulations bring the total to 624.

```bash
for shard in 0 1 2; do
    python paired_control.py --shard "$shard" --jobs 4
done
python paired_control.py
python pairing_effects.py
```

See `runs/flow_report/` for forecasts and `runs/pairing/` for exchange effects. Each field uses one water injector and three producers for 365 days. Breakthrough is the first daily water cut at or above 1%. All flow calculations follow generation and use common operating controls.

## Attribution and licensing

The Python implementation is available under the [MIT license](LICENSE). The network and diffusion code adapt [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) by Phil Wang.

The simulation deck template and its tables in [flow_bench.py](flow_bench.py) adapt [SPE10_MODEL2.DATA](https://github.com/OPM/opm-data/blob/eaa2261683a97027e057c2bc49612ad1c86390b3/spe10model2/SPE10_MODEL2.DATA), copyright © 2015 Statoil. The adapted deck is available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and its contents under [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). Changes include a 32³ window, two-phase flow, generated property arrays, four completed wells and a one-year schedule. The [OPM archive](https://github.com/OPM/opm-data) provides the separate source data and license notices.
