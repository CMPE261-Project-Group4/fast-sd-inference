# Efficient Latent Diffusion Optimization

**Improving inference speed while preserving image quality** — CMPE 261 course project.

| Member | SJSU ID | Focus |
|---|---|---|
| Ruixiang Huang | 013483639 | Model implementation, optimization experiments, performance evaluation |
| Dan Lam | 011383814 | Dataset preparation, image-quality evaluation, visualization |
| Haoran Jiang | 018321927 | Literature review, experiment analysis, report preparation |

We take a pretrained Stable Diffusion v1.5 pipeline (no training) and measure how
**fewer denoising steps**, **alternative schedulers (DDIM, DPM-Solver++)**, **FP16 inference**
and **feature caching (DeepCache)** affect latency, peak GPU memory, throughput and image quality
(CLIP Score, KID/FID, LPIPS-vs-baseline) — first one factor at a time, then combined.

---

## Repository layout

```
fast-sd-inference/
├── configs/
│   ├── base.yaml                 # baseline inference config (SD1.5, PNDM, 50 steps, FP32)
│   └── experiments/              # one file per ablation group; each lists runs as overrides on base
│       ├── 00_baseline.yaml
│       ├── 01_steps.yaml
│       ├── 02_schedulers.yaml
│       ├── 03_precision.yaml
│       ├── 04_deepcache.yaml
│       └── 05_combined.yaml
├── data/prompts/
│   ├── eval_prompts.jsonl        # FROZEN prompt set: 2,000 COCO + 1,632 PartiPrompts
│   ├── subsets/                  # debug, pilot, parti_550: rows of eval_prompts.jsonl
│   ├── README.md                 # how the set was built, counts, checksums
│   └── manual_prompts.yaml       # hand-written smoke-test prompts (not evaluated)
├── docs/hpc/                     # SJSU HPC guide: overview, development guide, plan, progress log
├── docs/related_work.md          # literature notes for the report's background section
├── env/                          # HPC environment: portable Python pin, site.sh
├── src/eldm/                     # importable package
│   ├── assets.py                 # pinned models + metric weights (offline HPC loading)
│   ├── config.py                 # YAML loading + override merging
│   ├── prompts.py                # prompt-set I/O
│   ├── pipeline.py               # builds the diffusers pipeline from a config
│   ├── benchmark.py              # timed generation loop (latency / memory / throughput)
│   ├── probes.py                 # hooks: UNet calls (NFE) and per-stage times
│   └── metrics.py                # CLIP Score (ViT-g/14, ViT-L/14), KID/FID, LPIPS
├── scripts/
│   ├── prepare_prompts.py        # COCO captions + PartiPrompts -> eval_prompts.jsonl + subsets/
│   ├── run_experiments.py        # run every run in an experiment file
│   ├── evaluate_quality.py       # compute quality metrics for generated images
│   ├── summarize.py              # aggregate into results/summary.csv + plots + image grids
│   ├── plot_report_figures.py    # report figures from the committed tables under report/
│   ├── factorial_effects.py      # effects + interactions of the 2^3 combined factorial
│   └── hpc/                      # SJSU HPC: environment, assets, datasets, check jobs (docs/hpc/)
├── tests/                        # fast CPU-only unit tests
├── notebooks/                    # exploration only — final numbers come from scripts/
├── report/                       # paper / slides; report/figures/ is populated by summarize.py
└── results/                      # git-ignored; one sub-folder per run
```

Each run writes to `results/<run_name>/`:

```
images/0000.png ...       # one image per prompt, same seed across all runs
config.yaml               # fully-resolved config (for reproducibility)
timings.jsonl             # per batch: latency, peak memory, NFE, stage times
perf.json                 # aggregated perf metrics + environment info (node, GPU, commit, TF32)
quality.json              # written by evaluate_quality.py: the run's means, KID/FID
quality_per_image.csv     # written by evaluate_quality.py: CLIP Scores and LPIPS per image
```

---

## Setup

**On the SJSU HPC, skip this section.** The team shares a prebuilt environment, models and
datasets there: start with [docs/hpc/README.md](docs/hpc/README.md), then follow
[docs/hpc/DEVELOPMENT.md](docs/hpc/DEVELOPMENT.md). The steps below are for a laptop.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

Install PyTorch for your platform first (see <https://pytorch.org/get-started/locally/>), e.g. on a CUDA 12.1 node:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Then the project and its dependencies:

```bash
pip install -e ".[dev]"
```

Local Macs can run everything end-to-end on `mps`/`cpu` for debugging with a handful of prompts,
but **all reported numbers must come from the same GPU type on HPC** (memory stats are CUDA-only).

The SD1.5 weights download automatically from Hugging Face on first use
(`stable-diffusion-v1-5/stable-diffusion-v1-5`). On HPC, set `HF_HOME` to scratch space.

---

## Workflow

### 1. The prompt set (frozen in Phase 4)

`data/prompts/eval_prompts.jsonl` holds 2,000 COCO 2017 val captions and all 1,632 PartiPrompts,
each with a fixed `id` and `seed` (plus `coco_image_id` for FID/KID references and PartiPrompts'
`challenge`). `data/prompts/subsets/` holds the `debug`, `pilot` and `parti_550` subsets, made of
the same rows. **Every experiment uses these exact files and these exact seeds.** They were built
on the SJSU HPC with the frozen defaults:

```bash
python scripts/prepare_prompts.py
```

[data/prompts/README.md](data/prompts/README.md) explains how, with the counts and checksums.
Don't regenerate them without the team's agreement.

### 2. Run experiments (Ruixiang)

```bash
python scripts/run_experiments.py configs/experiments/00_baseline.yaml
```

```bash
python scripts/run_experiments.py configs/experiments/01_steps.yaml --num-prompts 20
```

`--num-prompts` is for quick checks; omit it for real runs. Use `--only <run_name>` to rerun a single run.

On HPC: see [docs/hpc/DEVELOPMENT.md](docs/hpc/DEVELOPMENT.md#3-running-jobs). `scripts/hpc/submit_experiment.sh`
runs one or more experiment files as a Slurm job array, one run per task, then evaluates them; run the
same command again to resume, and only unfinished runs rerun. `scripts/hpc/run_gpu.slurm` runs a few
runs in one job.

### 3. Evaluate quality (Dan)

```bash
python scripts/evaluate_quality.py --runs "results/*" --baseline results/baseline
```

Always: CLIP Score per image with OpenCLIP ViT-g/14 (`clip_vitg`, primary) and CLIP ViT-L/14
(`clip_vitl`), and KID of the run's COCO images against the val2017 photos their captions describe
(`--coco-images`, the shared copy by default). FID only from 5,000 COCO images: below that,
`fid_skipped` says why. LPIPS to the baseline's image for the same prompt and seed with
`--baseline`. On HPC, `scripts/hpc/evaluate.slurm` runs this on a GPU, then checks and summarizes.

### 4. Summarize (Dan / Haoran)

```bash
python scripts/summarize.py --runs "results/*" --baseline results/baseline --out report/figures
```

Produces `results/summary.csv` (`--csv` to put it elsewhere): one row per run with latency,
speedup over `--baseline`, throughput, memory, NFE, stage times, the quality metrics, node and GPU.
Plus latency-vs-CLIP and memory plots, and side-by-side image grids.

### 5. Report figures and factorial analysis (Haoran)

Both scripts read only the committed tables under `report/`, so they run on a laptop without a GPU or `results/`:

```bash
python scripts/plot_report_figures.py   # report/figures/fig1_single_techniques.png, fig2_combined.png
python scripts/factorial_effects.py     # report/local4090/factorial_effects.csv, speedup_product_check.csv
```

The figures are not committed (see Git conventions); the current versions are in the team's Google Drive folder.

---

## Results so far

Full tables: `report/sweeps/` (A100, each technique alone) and `report/local4090/` (RTX 4090, combinations);
the detailed log with job IDs is [docs/hpc/PROGRESS.md](docs/hpc/PROGRESS.md). All runs use the 3,632 frozen prompts.
ΔCLIP is the mean per-prompt change in ViT-g/14 CLIP Score against the baseline on the same GPU, with its paired 95 % interval.

| Settings | GPU | Speedup | ΔCLIP [95 % CI] |
|---|---|---|---|
| FP16 | A100 | 4.03× | −0.01 [−0.04, +0.01] |
| DPM-Solver++ 20 steps | A100 | 2.48× | +0.13 [+0.04, +0.22] |
| DeepCache interval 3 | A100 | 2.47× | +0.07 [−0.03, +0.16] |
| PNDM 20 steps | A100 | 2.38× | −0.31 [−0.42, −0.21] |
| FP16 + DPM-Solver++ 20 | 4090 | 5.59× | +0.13 [+0.04, +0.22] |
| FP16 + DPM-Solver++ 20 + DeepCache i2 | 4090 | 8.83× | −0.02 [−0.13, +0.09] |
| FP16 + DPM-Solver++ 20 + DeepCache i3 | 4090 | 11.17× | −0.22 [−0.34, −0.09] |
| … the same at batch 4 | 4090 | 18.67× | −0.23 [−0.35, −0.10] |

- At 20 steps the sampler decides quality: PNDM loses, DDIM / DPM-Solver++ / Euler don't.
- In the 2³ factorial the only sizeable interaction is DPM-Solver++ 20 × DeepCache i3 on CLIP:
  γ = Δ(S+D) − Δ(S) − Δ(D) = −0.42 on the 4090 (−0.43 on the A100 in the report). `factorial_effects.csv`
  reports Yates effects, which are half of that contrast (S × C = −0.21). Together they leave 7 full UNet calls. Keeping 10 (interval 2, or 30 steps) removes the loss.
- Speedups don't multiply: the full combination reaches 80 % of the product of its singles,
  because the text encoder, VAE and per-step overhead don't shrink.
- Don't compare speedups across GPUs: FP16 gives 4.03× on the A100 but 2.22× on the 4090.

Background notes for the report: [docs/related_work.md](docs/related_work.md).

---

## Experiment matrix

| Group | File | Varies | Fixed |
|---|---|---|---|
| Baseline | `00_baseline.yaml` | — | PNDM, 50 steps, FP32, no cache |
| Steps | `01_steps.yaml` | 10 / 20 / 30 / 50 steps | PNDM, FP32 |
| Schedulers | `02_schedulers.yaml` | PNDM / DDIM / DPM-Solver++ / Euler × {20, 50} steps | FP32 |
| Precision | `03_precision.yaml` | FP32 vs FP16 | PNDM, 50 steps |
| Caching | `04_deepcache.yaml` | DeepCache interval 2 / 3 / 5 | PNDM, 50 steps, FP32 |
| Combined | `05_combined.yaml` | best settings stacked, plus leave-one-out ablations | — |

Add a new run by appending an entry to the relevant `runs:` list — only list the keys that differ from `base.yaml`.

---

## Reproducibility rules

1. Same prompts file, same per-prompt seeds, same resolution (512×512) and guidance scale (7.5) everywhere.
   Each prompt gets its own seeded `torch.Generator` on the CPU, as [diffusers recommends](https://huggingface.co/docs/diffusers/en/using-diffusers/reusing_seeds):
   a seed gives the same starting noise on any GPU model, a laptop or the CPU tests. The noise is
   drawn in float32 and passed to the pipeline as `latents`, so FP16 runs start from the same noise
   as FP32 ones ([diffusers#11056](https://github.com/huggingface/diffusers/issues/11056)).
2. Report perf numbers only from GPU runs on one hardware type; record the GPU name (saved in `perf.json`).
3. Warm-up iterations are excluded from timing; CUDA is synchronized before every timer read.
4. Never edit `results/` by hand. Re-run instead.
5. Final tables/plots must be regenerable with `scripts/summarize.py`.

## Git conventions

- `main` stays runnable. Work on short branches: `feat/deepcache`, `eval/fid`, `report/draft-1`.
- Open a PR and get one teammate's review before merging.
- Don't commit images, checkpoints or `results/` (see `.gitignore`); share them via [Google Drive](https://drive.google.com/drive/folders/1ZKumcjMlaab5vK-XfAzv53m8jytW0ufZ) / HPC paths.

## References

1. Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022.
2. Song et al., *Denoising Diffusion Implicit Models*, ICLR 2021.
3. Ma et al., *DeepCache: Accelerating Diffusion Models for Free*, CVPR 2024.
4. Lu et al., *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models*, arXiv:2211.01095, 2022.

More in [docs/related_work.md](docs/related_work.md).
