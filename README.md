# LLM_Crystal_CIF

Fine-tuning **Qwen2.5-7B-Instruct + LoRA** (via [Unsloth](https://github.com/unslothai/unsloth)) to generate full **CIF crystal structures** from a prompt of *reduced composition + target space-group number*, and a controlled experiment suite to disentangle **data composition, LoRA rank, curriculum, and GRPO**.

This repo is the code + data + results for a paper resubmission. The experimental design, the reviewer concerns it addresses, and the exact runs are documented in **[`experiment_framework.md`](experiment_framework.md)**.

> **Headline:** at matched volume *and* matched steps, adding MP-20 never beats the pure-MPTS-52
> baseline — match declines monotonically as the MP-20 share rises. The published
> *"combined beats baseline"* gain came from **volume, not composition**. That is the decisive
> reviewer concern, answered.

---

## What's here

Every script is launched **from the repository root** (`bash training/run_ratio_sweep.sh 2:7`); the launchers resolve their own location and `cd` back to the root, so `Data/` and `results/` paths resolve the same way they always did.

```
.
├── README.md                       # this file
├── experiment_framework.md         # the experiment plan (with completion status)
│
├── datasets/                          # dataset builders (leakage filter + volume assertions)
│   ├── build_composition_datasets.py  # fixed-volume composition sweep (24,000 crystals)
│   ├── build_curriculum_datasets.py   # curriculum phases; --budget_total caps the union to 24,000
│   └── build_ratio_datasets.py        # target-emphasis diagonal: data ratio == step ratio
│
├── training/                          # trainers and sweep launchers
│   ├── code_FineTune.py               # SFT trainer (Unsloth + LoRA), CLI-driven, pinned steps
│   ├── grpo_r32_from3000_discrete.py  # GRPO, discrete match-tier reward
│   ├── grpo_r32_from3000_continuous.py # GRPO, RMS-interpolated reward
│   ├── grpo_crystext_reward.py        # GRPO with CrysText's reward (see below)
│   ├── grpo_from_repair_mix_sft_target_aligned_v3.py  # earlier GRPO trainer
│   ├── run_composition_sweep.sh       # composition ratios
│   ├── run_curriculum_sweep.sh        # forward / reverse curricula + forgetting probe
│   ├── run_phase_split_sweep.sh       # switch-point (k) sweep, uncapped pools
│   ├── run_ratio_sweep.sh             # target-emphasis diagonal, 24k-matched
│   ├── run_rank_sweep.sh              # LoRA rank sweep
│   ├── run_datamatched.sh             # retired 2:7 control (superseded by ratio_2to7)
│   ├── run_crystext_grpo.sh           # crash-resume launcher for the CrysText-reward run
│   └── grpo_run.sh · grpo_continuous_all.sh · grpo_delayed_launch.sh · datamatch_chain.sh
│
├── evaluation/                        # generation, grading and analysis
│   ├── generate_cifs_vllm.py          # fast inference with vLLM (resumable, shard-based)
│   ├── generate_cifs_qwen_chat.py     # HuggingFace generate() fallback (same I/O contract)
│   ├── cif_structure_validator_mp52.py # grades generated CIFs (best-of-N match + RMS panel)
│   ├── run_eval_crystext.sh           # full-test eval: vLLM generate -> pymatgen validate
│   ├── grpo_eval_chain.sh             # eval chain for the GRPO checkpoints
│   ├── analyze_ratio_sweep.py         # paired McNemar over the frozen test set
│   ├── analyze_*.py                   # SFT / GRPO run + per-space-group + step analyses
│   ├── test_crystext_reward_parity.py # proves that reward == CrysText's, rung for rung
│   ├── track_crystext_reward.py       # reward-signal record: tiers, parse rate, group variance
│   └── collect_timings.py             # wall-clock per run
│
├── env/                               # environment setup and long-run babysitting
│   ├── setup_py312.sh                 # training + validation venv
│   ├── setup_vllm.sh                  # inference venv
│   ├── setup_crystext_env.sh          # training env for x86_64 + Blackwell
│   ├── run_with_retry.sh              # resumable-sweep watchdog
│   ├── stall_guard.sh                 # kills a wedged GPU stage (see Hardware notes)
│   └── README_GH200_SETUP.md          # GH200 / sm_90 runbook and attention-backend fix
│
├── release/                           # HuggingFace pushes
│   └── upload_to_hf.py · crystext_hf_upload.py · grpo_hf_upload.py · grpo_cont_hf_upload.py
│
├── Data/
│   ├── source/                     # original MP-20 / MPTS-52 train/val/test splits (gzipped)
│   ├── composition_sweep/          # composition datasets + manifest.json
│   ├── curriculum/                 # curriculum phase files + manifest_curriculum.json
│   └── ratio_sweep/                # diagonal datasets + manifest_ratio_sweep.json
│
└── results/                        # one subfolder per sweep; each run holds
    │                               #   predicted_cifs.csv.gz + validation/ panel
    ├── composition_sweep/          # comp_mp20_{00,25,50,75,100}
    ├── curriculum_order/           # curr_fwd / curr_rev + _p1 phase-1 forks (MP-20 probes)
    ├── phase_split/                # psplit_k1000 / k3000 / datamatch (uncapped pools)
    ├── ratio_sweep/                # ratio_1to7 ... ratio_4to3
    │   └── mcnemar_ratio_sweep.csv # paired significance tests
    ├── rank_sweep/                 # rank_r{16,32,64,128}_s{3407,1234}
    ├── grpo/                       # grpo_r32_from3000_{discrete,continuous} and
    │                               #   grpo_crystext_reward/ (2 evaluated checkpoints, plus
    │                               #   val_trace.jsonl (43 held-out checks), reward_trace.jsonl.gz
    │                               #   (26,568 completions), reward_group_trace.jsonl.gz (4,428
    │                               #   groups, within-group variance), reward_record.csv)
    └── training_times.csv          # spans every sweep
```

All `*.csv.gz` are gzip-compressed (CIF text compresses ~6–7×). `pandas.read_csv` reads `.gz`
transparently. Model weights / checkpoints are **not** committed — the LoRA adapters live at
[huggingface.co/shehrozashoaib/LLM_Crystal_CIF](https://huggingface.co/shehrozashoaib/LLM_Crystal_CIF).

---

## Environments

Two isolated Python envs (inference pins different torch/transformers than training):

| Env | Path | Used for | Key libs |
|---|---|---|---|
| **py312** | `/venv/py312` | training + validation | unsloth, trl 0.24, torch 2.10+cu128, pymatgen, seaborn |
| **vllm**  | `/venv/vllm`  | inference/generation | vllm 0.22, torch 2.11+cu130 |

vLLM *cannot* train; it is inference only. Training stays on Unsloth.
Build them with `env/setup_py312.sh` / `env/setup_vllm.sh`.

---

## The controls that make it causal

These are what turn "we got a higher number" into "we proved why" (full detail in
[`experiment_framework.md`](experiment_framework.md) §3):

- **Leakage filter** — every MP-20 `material_id` present in the MPTS-52 test∪val set is dropped
  before mixing (2,982 rows). Verified zero leakage in every train set, by assertion at build time.
- **Matched volume** — every run in the composition, rank and diagonal sweeps trains on exactly
  **24,000 unique crystals** (capped by the post-filter MP-20 pool of 24,154 — that's why 24k, not 27k).
- **Matched steps** — pinned **4,500** optimizer steps, early stopping off, effective batch 32,
  final model graded (not a best-eval-loss checkpoint) — so every run is compared at identical compute.
- **Matched exposure** — in the diagonal sweep the data split equals the step split, so **every phase
  runs exactly 6.00 epochs**, the same per-crystal exposure as a single-phase composition run. Without
  this, "more MP-20" silently also means "MP-20 seen more times."
- **Frozen test set** — graded on the full **8,096**-crystal MPTS-52 test set (a frozen 1,000 subset
  is also provided). Every run is graded on the *same* crystals, which is what makes the paired
  statistics below valid.
- **Paired statistics** — McNemar's exact test on per-material best-of-10 outcomes, so sub-1 pp
  differences are *resolved* rather than dismissed as noise.
- **Metric panel** — per-generation match, best-of-10, **RMSE** (strict matched + near-miss),
  validity, composition/space-group accuracy.

---

## Results

Best-of-10 structure match (pymatgen `StructureMatcher`) on the full 8,096-crystal MPTS-52 test set.
"strict-RMS" is the median RMS over matched structures.

### 1. Composition sweep — COMPLETE

Constant 24,000-crystal volume, pinned 4,500 steps; only the MP-20:MPTS-52 **ratio** varies.

| Ratio MP-20:MPTS-52 | best-of-10 | strict-RMS (Å) |
|---|---:|---:|
| 0:100 (pure MPTS-52 baseline) | 30.1% | 0.051 |
| 25:75 | **30.1%** | 0.052 |
| 50:50 | 29.5% | 0.048 |
| 75:25 | 28.2% | 0.044 |
| 100:0 (pure MP-20) | 26.4% | 0.039 |

**Finding.** At matched volume and steps, adding MP-20 does **not** beat the baseline: match peaks
at low MP-20 (0–25%) and falls monotonically to 26.6%. The published gain was **volume, not
composition**.

*Secondary:* more MP-20 → **tighter** matches (0.051 → 0.039 Å) but **fewer** of them. MP-20 teaches
precise high-symmetry geometry at the cost of low-symmetry coverage. Dominant failure mode
throughout: right composition (~92%), valid CIF (~76%), wrong geometry/symmetry — which the old
binary match metric hid.

### 2. Target-emphasis diagonal — COMPLETE

The composition sweep varies *what data* the model sees; the curriculum sweep varies *what order*.
This sweep varies **how much of the budget is spent on each domain**, holding everything else fixed.
The MP-20:MPTS-52 split is applied **identically to the data budget and the step budget**:

```
data_mp20  = round(24000 * X/(X+Y))     steps_mp20 = round(4500 * X/(X+Y))
```

Because the data fraction equals the step fraction, every phase runs **6.00 epochs** — identical
per-crystal exposure to the composition sweep. Only *where the emphasis falls* changes.

| Run | warm-up label `k` | MP-20 : MPTS-52 | MP-20 share | steps (P1+P2) | best-of-10 | strict-RMS |
|---|---:|---|---:|---|---:|---:|
| `comp_mp20_00` | 0 | 0 : 24,000 | 0% | 0 + 4500 | 30.1% | 0.050 |
| `ratio_1to7` | 500 | 3,000 : 21,000 | 12.5% | 563 + 3937 | **30.5%** | 0.052 |
| `ratio_2to7` | 1000 | 5,333 : 18,667 | 22.2% | 1000 + 3500 | 29.9% | 0.053 |
| `ratio_3to7` | 1500 | 7,200 : 16,800 | 30.0% | 1450 + 3050 | 29.5% | 0.052 |
| `ratio_3to4` | 2000 | 10,286 : 13,714 | 42.9% | 1929 + 2571 | 28.4% | 0.050 |
| `ratio_4to3` | 2500 | 13,714 : 10,286 | 57.1% | 2571 + 1929 | 27.8% | 0.053 |
| `comp_mp20_100` | 4500 | 24,000 : 0 | 100% | 4500 + 0 | 26.4% | 0.039 |

The `k` column is the warm-up index used on the curriculum figure's x axis, rounded to the
nearest 500 so the axis reads cleanly. **The `steps` column is what actually ran**, and the two
differ for three of the five runs (563 vs 500, 1450 vs 1500, 1929 vs 2000, 2571 vs 2500), because
the step split is set by the data ratio rather than chosen to land on a round number. Each run's
`validation/*_summary.txt` now carries the same mapping so a reader who opens a single result file
can tell which figure point it is. Quote the `steps` value in any text that describes the
experiment, and reserve `k` for referring to a position on the figure.

**Paired significance** (`results/ratio_sweep/mcnemar_ratio_sweep.csv`, McNemar exact, n = 8,096 paired):

| comparison | Δ | p | verdict |
|---|---:|---:|---|
| `ratio_1to7` vs baseline `comp_mp20_00` | +0.32 pp | 0.38 | **not significant** |
| `ratio_3to4` vs baseline | −2.51 pp | 2.0×10⁻¹² | **significant** |
| `ratio_1to7` vs `ratio_4to3` | +2.38 pp | 9.2×10⁻¹¹ | **significant** |
| `ratio_3to4` vs `ratio_4to3` | −0.44 pp | 0.22 | **not significant** |

**Findings.**
1. **A light MP-20 warmup does not help.** `ratio_1to7` (30.5%) is statistically
   indistinguishable from the pure-MPTS-52 baseline (30.1%, p = 0.38). The apparent +0.3 pp is noise.
2. **A heavy MP-20 emphasis genuinely hurts** — −2.5 pp at 42.9% MP-20, p ≈ 10⁻¹².
3. **The decline across the diagonal is real** (1:7 → 4:3, p ≈ 10⁻¹⁰), not an artefact of ordering.
4. **The tail is flat, not rising.** The 4:3 "uptick" over 3:4 is not significant (p = 0.22); the
   curve is best read as levelling off near ~28% rather than turning upward.

### 4. LoRA rank sweep — COMPLETE (2 seeds)

Pure MPTS-52, matched 4,500 steps, α = 2r; only rank changes. The % is the fraction of the model
optimized (trainable / (base 7.62 B + LoRA)).

| LoRA rank | % params optimized | best-of-10 (s3407 / s1234 / **mean**) | strict-RMS (Å) |
|---:|---:|---:|---:|
| r=16 | 0.53% | 28.1 / 28.5 / **28.3%** | 0.053 |
| r=32 | 1.05% | 29.9 / 30.2 / **30.0%** | 0.050 |
| r=64 | 2.08% | 31.3 / 31.3 / **31.3%** | 0.048 |
| r=128 | 4.07% | 33.4 / 33.9 / **33.6%** | **0.043** |

**Finding — no plateau, and it's real.** Match rises monotonically with rank (+1.3–2.3 pp per
doubling, biggest jump at 64→128). Going 0.53% → 4.07% of params buys **+5.3 pp** and is still
climbing — so rank is *not* the "weakest lever" the paper claimed, at least to ~4% of params. The
**seed spread is only 0.0–0.5 pp**, far below the inter-rank gaps. Matches also get **tighter**
(0.053 → 0.043 Å).

### 5. GRPO (RL, §4.4) — COMPLETE: negative

Forked from the r=32 SFT checkpoint-2000, 2,500 GRPO steps → 4,500 total (matched to continued-SFT).

| model | reward | group | best-of-10 | strict-RMS (Å) |
|---|---|---:|---:|---:|
| **continued-SFT** (baseline, same fork) | — | — | **30.1%** | **0.050** |
| GRPO final | discrete | 10 | 25.4% | 0.070 |
| GRPO final | continuous | 10 | 25.0% | 0.065 |

**GRPO underperforms continued-SFT by ~5 pp at matched compute — regardless of reward shape or group
size**, and its RMS is *worse* too. Diagnostics explain why: training reward stayed **flat** across
all 2,500 steps with a live advantage signal (`frac_reward_zero_std=0`) and non-trivial policy
movement (KL≈0.25) — RL moved the policy, but the match-reward objective yielded no improvable
gradient from a near-converged SFT prior. The reward *shape* wasn't the bottleneck; the objective is.

**Cross-check with an external reward.** To test whether the reward *design* was the culprit, we
re-ran GRPO with the scoring function from [CrysText](https://github.com/truptimohanty/CrysText)
copied verbatim (and their hyperparameters and batch geometry), from the r=32 SFT adapter:

| model | reward | best-of-10 | strict-RMS (Å) |
|---|---|---:|---:|
| **SFT start point** (`rank_r32_s3407`) | — | **30.1%** | **0.050** |
| GRPO @ step 150 | CrysText, verbatim | 29.8% | 0.053 |
| GRPO @ step 1150 | CrysText, verbatim | 24.3% | 0.108 |

Their reward *preserves* the SFT model early — 29.8% vs 29.9%, inside noise on 8,096 samples —
where our discrete/continuous rewards give up ~2 pp. So reward shape does matter at the margin.
But it still never **beats** SFT, and it degrades the same way with more steps (−5.6 pp by step
1150, with matches twice as loose). A third reward design reaching the same ceiling is independent
support for the conclusion above: **the objective, not the reward shape, is the bottleneck.**
Details, traces and the surviving adapter: the [CrysText-reward section](#grpo-with-the-crystext-reward-external-reward-baseline) below.

---


### Run it

```bash
bash env/setup_crystext_env.sh                      # -> /venv/py312 (torch cu128, trl 0.24, unsloth, pymatgen)

# prove the reward is bit-identical to CrysText's before spending GPU-hours
git clone https://github.com/truptimohanty/CrysText ../CrysText
/venv/py312/bin/python evaluation/test_crystext_reward_parity.py --n 10

# 2-step wiring check on a small model
GRPO_SMOKE=1 GRPO_START_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
  /venv/py312/bin/python training/grpo_crystext_reward.py

# the real run (crash-resume loop, same pattern as training/grpo_run.sh)
GRPO_START_MODEL=experiments/rank_r32_s3407/checkpoints/checkpoint-3000 \
  bash training/run_crystext_grpo.sh

# reward-signal record at any point during/after training
/venv/py312/bin/python evaluation/track_crystext_reward.py --window 50 --csv reward_record.csv

# full 8,096-material test eval: vLLM generate -> pymatgen validate
bash env/setup_vllm.sh                              # -> /venv/vllm
bash evaluation/run_eval_crystext.sh best                  # SYSTEM_PROMPT=sft for comparability with results/
```

`evaluation/test_crystext_reward_parity.py` lifts both scorers out of their source files (neither is
importable — both build a model at import time) and runs them head-to-head on real MPTS-52
CIFs plus mutations that span every rung: **180/180 identical, rewards spanning
`{-2.0, 1.0, 1.5, 1.75, 2.0, 2.5, 3.0}`**. Note that rigid translation and uniform volume
scaling are *not* useful mutations — StructureMatcher normalises both — so the test perturbs
sites individually and applies anisotropic strain.

**Env overrides:** `GRPO_START_MODEL`, `GRPO_START_TOKENIZER`, `GRPO_OUTPUT_DIR`,
`CRYSTEXT_RAW_COMPLETION=1`, `CRYSTEXT_HPARAMS=1` (their lr `1e-6`, `temperature 1.0`,
`num_generations 6`, `weight_decay 0.1`, `warmup_ratio 0.1`, `paged_adamw_8bit`, linear schedule,
grad-clip 0.1), `GRPO_PDBS` / `GRPO_GRAD_ACCUM` / `GRPO_NUM_GEN` (batch geometry),
`GRPO_MAX_STEPS`, `GRPO_SAVE_STEPS`, `GRPO_BETA`, `GRPO_SMOKE=1`.

> **Reward scale.** CrysText's range is `[-2, 3]`, ours was `[-0.5, 1.05]`. GRPO normalises
> advantages by within-group std, so the scale itself is not the lever — the *shape* is. When
> comparing runs, read `has_match_variance` in `reward_group_trace.jsonl`, not `reward_mean`:
> mean reward is dominated by the partial credit their ladder pays for parseable-but-unmatched
> structures, and it moved far less than test-set match did (2.14 → 1.71 while best-of-10 fell
> 29.8% → 24.3%).

---

## Reproduce it

```bash
# 1. build datasets (writes Data/<sweep>/ + a manifest with leakage + volume assertions)
/venv/py312/bin/python datasets/build_composition_datasets.py
/venv/py312/bin/python datasets/build_curriculum_datasets.py            # --budget_total 24000 by default
/venv/py312/bin/python datasets/build_ratio_datasets.py 1:7 2:7 3:7 3:4 4:3

# 2. run any sweep: train -> generate -> validate, resumable end to end
training/run_composition_sweep.sh 00 25 50 75 100
training/run_ratio_sweep.sh 3:4 4:3
training/run_rank_sweep.sh 16 32 64 128

# 3. paired significance over the frozen test set
/venv/py312/bin/python evaluation/analyze_ratio_sweep.py
```

Seeded replicates (one seed drives sampling, LoRA init, data order and vLLM; one procedure for every seed):

```bash
# curriculum switch-point sweep, k = 0 500 1000 1500 2000 2500 4500 MP-20 steps of 4,500
/venv/py312/bin/python datasets/build_curriculum_k_sweep.py --seed <SEED>
SEED=<SEED> bash training/run_curriculum_k_sweep.sh
# composition sweep, 25/50/75% MP-20 (0% / 100% are the k-sweep's k=0 / k=4500 runs, asserted by the builder)
/venv/py312/bin/python datasets/build_composition_seeded.py --seed <SEED>
SEED=<SEED> DATA_DIR=Data/composition_sweep_s<SEED> PREFIX=comps<SEED> \
  RESULTS_DIR=results/composition_sweep_s<SEED> bash training/run_curriculum_k_sweep.sh 25 50 75
# optional: push adapters to HF and CSVs/validation to GitHub as each run completes
SEED=<SEED> /venv/main/bin/python release/curriculum_k_sweep_publish.py
```


Every stage is skipped if its output already exists, so a killed sweep resumes where it stopped.
Generation is checkpointed per 1,000-prompt shard, and a partial output CSV is **regenerated rather
than graded** (a row-count check, not a file-existence check — an earlier version of this pipeline
could silently validate a truncated test set).

Knobs: `MAX_STEPS`, `RET_SEQS`, `TEST_CSV`, `TEST_N`, `GPU_MEM_UTIL`, `GEN_CHUNK`, `SAVE_STEPS`,
`MICRO_BATCH`/`GRAD_ACCUM` (product pinned to the matched effective batch of 32), `ARCH`.

---

## Hardware notes

Results were produced on two machines. Nothing about the science depends on which, but the setup does:

**NVIDIA GH200 (Hopper sm_90, aarch64)** — composition, rank, curriculum, phase-split, GRPO, and the
1:7/2:7/3:7 diagonal points. Needs a specific attention-backend fix to train without OOM; read
**[`env/README_GH200_SETUP.md`](env/README_GH200_SETUP.md)** before installing. `training/code_FineTune.py` selects
the path via `--arch {auto,a100,gh200}`.

**NVIDIA RTX PRO 6000 Blackwell (sm_120, x86_64)** — `ratio_3to4`, `ratio_4to3`. Caveats found there:

- **vLLM's FlashInfer path fails on sm_120 with a CUDA < 12.9 toolkit**, reporting the misleading
  `FlashInfer requires GPUs with sm75 or higher`. Root cause: FlashInfer resolves the CUDA version
  from the *system* `nvcc` (12.8 in this image) rather than torch's bundled runtime (cu130), then
  refuses SM 12.x — the sm75 message is vLLM re-raising it. It bites in two places, so both need
  routing around: `VLLM_USE_FLASHINFER_SAMPLER=0` for the sampler and
  `VLLM_ATTENTION_BACKEND=FLASH_ATTN` for attention (the runners set both automatically).
  Installing a CUDA ≥ 12.9 toolkit also fixes it.
- **Intermittent segmentation faults** hit training *and* inference across three independent stacks
  (unsloth+xformers, unsloth+cuDNN, and vLLM on a different torch/CUDA build) — most consistent with
  a driver/hardware issue rather than a library bug. The pipeline is built to survive them:
  `--save_steps` keeps checkpoints tighter than the mean time-to-failure, generation resumes per
  shard, and `env/stall_guard.sh` kills a stage whose GPU sits idle (a segfaulting vLLM `EngineCore` can
  leave the parent process blocked forever, which a plain exit-code watchdog will never notice).
- For long unattended runs, drive the sweep from a process supervisor rather than `nohup` — see the
  `env/run_with_retry.sh` + `env/stall_guard.sh` pairing.

---

## Authors

- **Shehroz Ahmad Shoaib** — [shehrozashoaib@gmail.com](mailto:shehrozashoaib@gmail.com)
- **Dr. Burhan SaifAddin** — [burhan.saifaddin@kfupm.edu.sa](mailto:burhan.saifaddin@kfupm.edu.sa)
