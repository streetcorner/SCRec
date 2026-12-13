# SCRec

**SCRec: Hierarchical Simplicial Modeling for Self-Supervised Recommendation**

SCRec learns user and item embeddings from implicit feedback. It aligns a local graph encoder with a first-order simplicial diffusion view and concatenates the first- and second-order views for a second BPR ranking term. This repository contains the B1+B2 model, graph construction, validation search and full-catalog evaluation for Yelp, Gowalla and Tmall.

## Run SCRec

The following commands reproduce the **Yelp train + validation refit** using the configuration selected on validation Recall@20. Use `gowalla` or `tmall` in the same commands for the other benchmarks.

```bash
git clone https://github.com/streetcorner/SCRec.git
cd SCRec
conda env create -f environment.yml
conda activate screc

# Yelp is distributed as a RAR archive. On Debian/Ubuntu:
sudo apt-get install libarchive-tools

python prepare.py yelp
CUDA_VISIBLE_DEVICES=0 python run.py yelp --stage refit
python verify.py yelp
```

The default stage is `refit`. The launcher starts one PyTorch process, builds the operators on the CPU, trains on the selected GPU and saves the final checkpoint, training log, configuration and test rankings in `work/runs/yelp/refit/`. Expect a longer first run while constructing the graphs. To reproduce all three released defaults:

```bash
python prepare.py all
for dataset in yelp gowalla tmall; do
  CUDA_VISIBLE_DEVICES=0 python run.py "$dataset" --output "work/reproduction/$dataset"
  python verify.py "$dataset" --rankings "work/reproduction/$dataset/per_user_test.npz"
done
```

## Environment and resources

Reference experiments used Linux x86-64 and **one NVIDIA GeForce RTX 3090 (24 GiB) per training run**, with NCCL and the CUDA 12.4 build of PyTorch. The experiment's Conda environment used Python 3.9.13. The YAML recreates the Python runtime and pins the scientific packages and matching PyG binary wheels. A CUDA 12.4-compatible NVIDIA driver is required for GPU training.

| Component | Reference version |
|---|---|
| Python / PyTorch | 3.9.13 / 2.4.0+cu124 |
| PyTorch Geometric | 2.1.0.post1 distribution (reports 2.1.0 on import) |
| torch-scatter / torch-sparse | 2.1.2+pt24cu124 / 0.6.18+pt24cu124 |
| NumPy / SciPy / Numba | 1.26.3 / 1.13.1 / 0.60.0 |
| NetworkX / Transformers | 3.0 / 4.53.2 |

The default graph builder uses eight CPU processes. Use `--workers 2` to reduce parallelism. Allow sufficient host RAM and disk for the sparse diffusion operators, particularly on Gowalla. Put `--work-dir /path/to/large/disk/screc` on **each** command to relocate downloads, data, graph caches and default outputs. Search and refit use separate graph caches. The launcher reuses completed matching caches. Supply a fresh `--output` to repeat a run while preserving its artifacts.

## Data and splits

`prepare.py` downloads immutable upstream artifacts, checks their SHA-256 before reading them, and creates four SciPy sparse matrices per dataset: `train.npz`, `validation.npz`, `test.npz` and `merged.npz`. Each matrix is users × items. The preparation checks disjointness and verifies the shape and ordered interaction IDs against the reference split fingerprints.

| Dataset | Users | Items | Train | Validation | Test | Train / validation / test |
|---|---:|---:|---:|---:|---:|---|
| Yelp | 29,601 | 24,734 | 1,069,128 | 152,732 | 305,466 | 70 / 10 / 20 |
| Gowalla | 50,821 | 57,440 | 911,886 | 260,539 | 130,270 | 70 / 20 / 10 |
| Tmall | 47,939 | 41,390 | 1,833,572 | 523,878 | 261,939 | 70 / 20 / 10 |

Yelp uses the upstream HCCF train, validation and test matrices. Gowalla and Tmall keep the LightGCL test sets and draw validation interactions from the released training set. We hold out 2/9 of that set using per-user quotas and split seed `20261110`, retaining training support for each previously observed user and item. The merged matrix is the disjoint union of training and validation interactions. [HCCF Yelp archive](https://github.com/akaxlh/HCCF/blob/44fd8198fe4104c88fb68ff5e64dc3244620aa2b/Data/yelp.rar) · [LightGCL benchmark files](https://github.com/HKUDS/LightGCL/tree/5590453ad86782f58017e58d0b698d7f32175be3/data)

## Model selection and defaults

For each dataset, we evaluated all eight combinations of alignment weight λ₁ ∈ {0.01, 0.05}, temperature τ ∈ {0.10, 0.15} and dropout ∈ {0, 0.10}. Each run used the training interactions for graph construction and fitting, and evaluated validation Recall@20 after each of 100 epochs. We selected the highest user-macro validation Recall@20, breaking ties by earlier epoch and then grid order. A candidate with nonfinite loss is ineligible. The refit rebuilds the graph on train + validation, reinitializes the model with seed 42 and trains for the selected number of epochs. The cosine scheduler retains its original 100-epoch horizon.

All three validation-selected configurations use zero edge dropout.

| Dataset | Layers | λ₁ | τ | HiPPR pruning¹ | Refit epochs |
|---|---:|---:|---:|---|---:|
| Yelp | 2 | 0.05 | 0.10 | Absolute, 1e-4 | 90 |
| Gowalla | 2 | 0.01 | 0.10 | Row quantile, 0.90 | 92 |
| Tmall | 1 | 0.05 | 0.10 | Absolute, 1e-4 | 98 |

¹ Keep entries strictly above the cutoff. For Gowalla, compute the quantile over positive entries separately for each source row and order.

Shared settings: embedding dimension 64, AdamW learning rate 0.003, weight decay 0.001, 1% warmup followed by cosine decay, 256 seed users per batch, fanouts [10, 5], maximum simplicial order 2, diffusion α = 0.15 and ε = 1e-8. Graph construction samples 1% of eligible co-occurrence pairs per neighborhood, with at least one pair when available. Both user pairs and item pairs are eligible when they share at least three neighbors (ω ≥ 3). The alignment term uses λ₁. The `inter_batch` field is retained for compatibility with archived configurations. [Yelp defaults](configs/yelp.json) · [Gowalla defaults](configs/gowalla.json) · [Tmall defaults](configs/tmall.json)

### Validate a default, then optionally refit it

Each dataset has a checked-in default. To fit just that configuration on the training split and inspect its validation history, use the following Yelp example:

```bash
python prepare.py yelp
CUDA_VISIBLE_DEVICES=0 python run.py yelp --stage validate
```

This writes the best validation checkpoint and its selected epoch to `work/runs/yelp/validate/`. To use that selection in a fresh train + validation refit:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py yelp --stage refit --selection work/runs/yelp/validate/selection.json --output work/runs/yelp/refit-from-default
```

Use the published 90-epoch Yelp selection directly with the quick-start command above. The same validation-only and refit options work with the Gowalla and Tmall defaults.

### Optional: repeat the search

To repeat both phases for Yelp, run:

```bash
python prepare.py yelp
CUDA_VISIBLE_DEVICES=0 python run.py yelp --stage search
CUDA_VISIBLE_DEVICES=0 python run.py yelp --stage refit \
  --selection work/runs/yelp/search/selection.json \
  --output work/runs/yelp/refit-from-search
python verify.py yelp --rankings work/runs/yelp/refit-from-search/per_user_test.npz
```

The same two-stage procedure applies to Gowalla and Tmall. The search writes each trial's validation history and best checkpoint. Only the final refit reads test labels for scoring, after saving the fitted checkpoint.

## Evaluation and verification

After refitting, SCRec evaluates the model once on the test set. It ranks the full item catalog for each user, masks interactions used in the final fit, and averages Recall and NDCG at 20 and 40 across users with test interactions.

`python prepare.py all --verify-only` checks the interaction fingerprints for each split. After training, run `python verify.py yelp` to recompute the metrics from the saved top-40 rankings and check that the recommendations exclude interactions used for fitting. Use `gowalla` or `tmall` to check the other datasets.

For a fresh fit, the verifier compares each metric with the recorded seed-42 reference for this repository's train + validation refit. The default absolute tolerance is 0.001. See the paper for the benchmark results reported at AAAI.

The repository smoke check builds both types of HiPPR operators and exercises validation selection and final scoring on a small graph. Run `python tests/smoke.py` in the environment above.

## Implementation

- `prepare.py` reconstructs the benchmark splits. `run.py` handles graph caches, the optional search and the final fit.
- `src/gen_ppr.py` and `src/cal_ppm.py` implement simplicial diffusion and graph augmentation. For second-order diffusion, SCRec adapts the SOR-based residual push of Chen et al. to pass residuals between vertices and their incident triangles. [Accelerating Personalized PageRank Vector Computation (KDD 2023)](https://doi.org/10.1145/3580305.3599251) · [AccPPR implementation](https://github.com/ccczhen/AccPPR)
- `src/model.py` defines SCRec. `src/train.py` runs optimization and `src/evaluation.py` implements full-catalog ranking and checkpoint selection.
- `configs/yelp.json`, `configs/gowalla.json` and `configs/tmall.json` store the validation-selected settings. `configs/splits.json` identifies each data split by its fingerprint. `configs/reference.json` supplies the seed-42 reference values for `verify.py`.

## Citation

Yumeng Wang, Wenjun Wang, Qiyao Peng, Mingqiao Zhang, and Minglai Shao. *SCRec: Hierarchical Simplicial Modeling for Self-Supervised Recommendation*. AAAI 2027. [Citation metadata](CITATION.cff)

Qiyao Peng is the corresponding author.

```bibtex
@inproceedings{wang2027screc,
  author    = {Wang, Yumeng and Wang, Wenjun and Peng, Qiyao and Zhang, Mingqiao and Shao, Minglai},
  title     = {{SCRec}: Hierarchical Simplicial Modeling for Self-Supervised Recommendation},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
