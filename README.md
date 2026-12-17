# Timestep gradient conflicts in MNIST diffusion training

How often do gradients from different noise levels disagree, and does that disagreement track generation quality? This study trains the same 400-step DDPM with SGD, RMSprop, Adam and SGD-based SAM. Each optimizer uses seeds 17, 29 and 43 for 50,000 updates per run. The repository includes the training code, evaluation code and recorded measurements.

## Verify the reported results on CPU

The audit requires Python 3.10 or later and only the standard library. Run these commands from a terminal.

```bash
git clone https://github.com/1003lky/optimization-project.git
cd optimization-project
python audit_conflicts.py results > audit.json
python -c "import json; w=json.load(open('audit.json'))['methods']['sgd']['windows'][-1]['training']; print(w['any'], w['draws'], w['negative_row_sum'])"
```

The expected output is `13446 30000 3`. This CPU path uses [the checkpoint table](results/checkpoints.csv) and [60 window summaries](results/window_geometry.csv). It checks consistency and reproduces the reported statistics from aggregates. Each summary contains the sum of absolute cosines over negative pairs and the count of batches with a negative Gram row sum. The CUDA pipeline generates fresh per-update matrices and generated images and recomputes FID.

Each batch contains 16 examples per timestep interval A (0–99), B (100–199), C (200–299) and D (300–399). For each interval, the model computes the gradient of its mean noise-prediction loss before the optimizer step or SAM perturbation. A negative off-diagonal Gram entry counts as one pair conflict. A batch with one or more such pairs contributes once to `any`.

In SGD's final 10,000-update window across three seeds, 13,446 of 30,000 batches contained a conflict. Only three had a negative Gram row sum. That second criterion predicts a first-order loss increase for at least one interval under an equal-weight mean-gradient step. For adaptive methods and SAM, this is a reference direction. Each held-out checkpoint also has 256 paired draws at each of three nested sample sizes (16, 64 and 256 examples per interval).

## Rebuild the report figures

```bash
python -m pip install numpy==1.26.3 matplotlib==3.9.4
python figures.py results audit.json figures
```

The script writes `geometry.png`, `quality.png`, `pairs.png` and `samples.png` under `figures/`. The sample panel uses a fixed order across training seeds.

## Train and evaluate from scratch

Use Linux, Python 3.10 or 3.11, a CUDA-capable NVIDIA GPU and a driver compatible with CUDA 12.1. The training, probing and sampling routines use CUDA graphs. From the repository root, run the following in Bash.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python reproduce.py smoke
python reproduce.py all
```

The CPU smoke check uses synthetic inputs to test the U-Net, schedule, gradient averaging and sign counts. The full run performs 12 pilots and 12 main training runs. It evaluates five checkpoints per run, generating 5,000 images per checkpoint with 400 ancestral DDPM steps each. Allow for substantial GPU time. Small numerical differences can accumulate across hardware and software versions.

To run individual stages, replace `all` with a stage name in the order below.

| Stage | Computation |
| --- | --- |
| `prepare` | Download and checksum MNIST and the pytorch-fid Inception weights. |
| `tune` | Select a constant learning rate per method by mean validation MSE at steps 300, 500 and 700 on pilot seed 79. Skip this stage in a clean checkout to use [the original rates](src/rates.json). |
| `train` | Train the four optimizers and save checkpoints every 10,000 updates. Reruns resume from the latest 2,500-step recovery snapshot and skip completed runs. |
| `probe` | Repeat the gradient measurements on held-out data with each checkpoint frozen. |
| `reference` | Fit a digit classifier for secondary diagnostics and compute Inception statistics for 55,000 MNIST training examples. |
| `sample` | Generate images with the saved raw weights and compute FID and digit statistics. |
| `collect` | Match checkpoint hashes, aggregate the runs and write the raw archives and checkpoint table. |
| `analyze` | Compute the original trajectory and pair summaries and render diagnostic plots. |

Use a fresh output directory when changing training settings. The archived measurements in `results/` remain separate from newly trained runs. To audit new results and rebuild the figures, run the following.

```bash
fresh=src/standard_ddpm/results/ddpm400
python audit_conflicts.py "$fresh" --export-geometry "$fresh/window_geometry.csv" > audit-fresh.json
python figures.py "$fresh" audit-fresh.json figures-fresh
```

When the results directory has a locally generated `gradient_draws.zip`, the audit uses it to check all 600,000 updates and 46,080 validation-probe observations against the checkpoint table. This path independently calculates the cosine sums and row-sum counts. The JSON field `source` records which path ran.

## Implementation and attribution

The model has 1,623,169 trainable parameters. [Training](src/train400.py) uses a linear variance schedule from 0.0001 to 0.02 and unweighted noise MSE. [Sampling](src/standard_quality.py) uses fixed posterior variance, a clipped clean estimate, shared random streams and no EMA. [FID](src/fid5k.py) uses pytorch-fid 0.3.0 with 2,048-dimensional pool3 features. Grayscale pixels are repeated across RGB channels.

The [vendored U-Net](src/ddpm_impl/) is from [OpenAI improved-diffusion, revision 1bc7bbbd](https://github.com/openai/improved-diffusion/tree/1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5), distributed under its [MIT license](src/ddpm_impl/LICENSE). The wrapper caches the published sinusoidal embeddings for integer timesteps. The experiment follows [Ho et al., DDPM](https://arxiv.org/abs/2006.11239) and uses [pytorch-fid](https://github.com/mseitzer/pytorch-fid) for the feature extractor.
