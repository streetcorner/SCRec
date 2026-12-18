# SCRec

**SCRec: Hierarchical Simplicial Modeling for Self-Supervised Recommendation** (AAAI 2027)

SCRec learns user and item embeddings from implicit feedback. During training, it aligns a local graph encoder with a first-order simplicial diffusion view and concatenates the first- and second-order views for a second BPR ranking term. Inference uses only the local encoder. This repository covers graph construction, validation search, training and full-catalog evaluation on Yelp, Gowalla and Tmall.

[Installation](#installation) · [Quick start](#quick-start) · [Data and splits](#data-and-splits) · [Configurations](#configurations) · [Evaluation](#evaluation) · [Citation](#citation)

## Installation

SCRec was developed on Linux x86-64 with one NVIDIA GeForce RTX 3090 (24 GiB) per training run. GPU training requires a driver compatible with CUDA 12.4.

```bash
git clone https://github.com/streetcorner/SCRec.git
cd SCRec
conda env create -f environment.yml
conda activate screc
```

[environment.yml](environment.yml) pins Python 3.9.13, PyTorch 2.4.0 and the matching PyTorch Geometric packages. Run `python tests/smoke.py` to check the installation on a small synthetic graph.

## Quick start

The Yelp data comes as a RAR archive, which needs `bsdtar` or `unrar`. On Debian or Ubuntu, run `sudo apt-get install libarchive-tools`.

```bash
python prepare.py yelp
CUDA_VISIBLE_DEVICES=0 python run.py yelp
python verify.py yelp
```

`prepare.py` downloads the data and builds the splits. `run.py` builds the diffusion operators on the CPU, trains on the combined training and validation sets with the selected configuration and evaluates on the test set. The checkpoint, training log, configuration and test rankings are saved in `work/runs/yelp/refit/`. The first run takes longer because it constructs the graph.

Use `gowalla` or `tmall` in the same commands for the other datasets. To run all three:

```bash
python prepare.py all
for dataset in yelp gowalla tmall; do
  CUDA_VISIBLE_DEVICES=0 python run.py "$dataset" --output "work/all/$dataset"
  python verify.py "$dataset" --rankings "work/all/$dataset/per_user_test.npz"
done
```

| Option | Use |
|---|---|
| `--workers 2` | Reduce the number of CPU processes for graph construction (default 8) |
| `--work-dir PATH` | Relocate data, graph caches and default outputs. Pass it to every command. |
| `--output PATH` | Save a run in a new directory. Existing runs are never overwritten. |

The diffusion operators need substantial RAM and disk space, particularly on Gowalla.

## Data and splits

`prepare.py` downloads pinned upstream files, checks their SHA-256 and writes `train.npz`, `validation.npz`, `test.npz` and `merged.npz` for each dataset. Each file is a sparse users × items matrix.

| Dataset | Users | Items | Train | Validation | Test | Train / validation / test |
|---|---:|---:|---:|---:|---:|---|
| Yelp | 29,601 | 24,734 | 1,069,128 | 152,732 | 305,466 | 70 / 10 / 20 |
| Gowalla | 50,821 | 57,440 | 911,886 | 260,539 | 130,270 | 70 / 20 / 10 |
| Tmall | 47,939 | 41,390 | 1,833,572 | 523,878 | 261,939 | 70 / 20 / 10 |

Yelp uses the upstream HCCF train, validation and test matrices. Gowalla and Tmall keep the LightGCL test sets and draw validation interactions from the released training set. We hold out 2/9 of that set using per-user quotas and split seed `20261110`, retaining training support for each previously observed user and item. The merged matrix is the disjoint union of training and validation interactions. [HCCF Yelp archive](https://github.com/akaxlh/HCCF/blob/44fd8198fe4104c88fb68ff5e64dc3244620aa2b/Data/yelp.rar) · [LightGCL benchmark files](https://github.com/HKUDS/LightGCL/tree/5590453ad86782f58017e58d0b698d7f32175be3/data)

## Configurations

We selected each configuration by validation Recall@20 over λ₁ ∈ {0.01, 0.05}, temperature τ ∈ {0.10, 0.15} and edge dropout ∈ {0, 0.10}, training each candidate for 100 epochs and scoring it on validation after every epoch. The final model is trained from scratch on train + validation for the number of epochs at which the selected candidate scored best.

| Dataset | Layers | λ₁ | τ | Dropout | HiPPR pruning | Final epochs |
|---|---:|---:|---:|---:|---|---:|
| [Yelp](configs/yelp.json) | 2 | 0.05 | 0.10 | 0 | Absolute, 1e-4 | 90 |
| [Gowalla](configs/gowalla.json) | 2 | 0.01 | 0.10 | 0 | Row quantile, 0.90 | 92 |
| [Tmall](configs/tmall.json) | 1 | 0.05 | 0.10 | 0 | Absolute, 1e-4 | 98 |

All datasets use:

- **Model.** Embedding dimension 64, simplicial order 2, diffusion α = 0.15 and ε = 1e-8.
- **Optimization.** AdamW with learning rate 0.003 and weight decay 0.001, 1% warmup and a 100-epoch cosine schedule, 256 seed users per batch, fanouts [10, 5] and seed 42.
- **Graph construction.** User pairs and item pairs are eligible when they share at least three neighbors. We sample 1% of the eligible pairs in each neighborhood, with at least one pair when available.

### Repeat the model selection

To run the full search on Yelp and train the final model with the result:

```bash
python prepare.py yelp
CUDA_VISIBLE_DEVICES=0 python run.py yelp --stage search
CUDA_VISIBLE_DEVICES=0 python run.py yelp --stage refit \
  --selection work/runs/yelp/search/selection.json \
  --output work/runs/yelp/refit-from-search
python verify.py yelp --rankings work/runs/yelp/refit-from-search/per_user_test.npz
```

The search saves the selected configuration in `selection.json` and each candidate's validation history and best checkpoint in its own `grid_XX/` folder. Use `--stage validate` to train only the default configuration on the training split and record its validation history.

## Evaluation

SCRec ranks the full item catalog for each user, masks the interactions used in training and averages Recall and NDCG at 20 and 40 over users with test interactions. The final model is evaluated once on the test set after its checkpoint is saved.

`verify.py` recomputes the metrics from the saved top-40 rankings and compares them with the seed-42 values in [configs/reference.json](configs/reference.json), using an absolute tolerance of 0.001.

## Implementation

- `prepare.py` reconstructs the benchmark splits. `run.py` handles graph caches, the optional search and the final fit.
- `src/gen_ppr.py` and `src/cal_ppm.py` implement simplicial diffusion and graph augmentation. For second-order diffusion, SCRec improves on the SOR-based residual push of Chen et al., extending it to pass residuals between vertices and their incident triangles. [Accelerating Personalized PageRank Vector Computation (KDD 2023)](https://doi.org/10.1145/3580305.3599251) · [AccPPR implementation](https://github.com/ccczhen/AccPPR)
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

## License

This code is distributed under the [MIT License](LICENSE).
