# BCG-Former

Gaurav Sharma and Eungjoo Lee. [BCG-Former: Toward Pareto-Efficient Hyperspectral Image Classification via Band-Contextual Gating](https://ieeexplore.ieee.org/document/11735068). IEEE JSTARS, 2026.

The model combines convolutional features with a transformer for hyperspectral image classification.

1. **Band-Contextual Gating (BCG)** — Conv1d context and learned temperature over CNN feature channels
2. **Spectral Summary Token** — BCG-gated spectral representation injected as a learned token that attends jointly with spatial tokens, forming a spectral-spatial bridge
3. **Linear Attention with RoPE** — ELU-kernel linear attention (O(N) complexity) with single-pass Rotary Positional Encoding

## Repository Structure

```
├── model.py          # BCGFormer architecture
├── dataset/              # HSI benchmark datasets (.mat files) (Add this folder and download the datasets)
├── benchmark.py          # Example multi-seed experiment
├── test_protocol.py      # Synthetic CPU regression tests
├── main.py               # Training, evaluation, and classification map generation
├── evaluation.py         # Metrics and GFLOPs utilities
└── requirements.txt
```

## Datasets

The following benchmark datasets are supported:

| Dataset | Abbreviation |
|---|---|
| Pavia University | `pavia` |
| Houston 2013 | `houston` |
| Houston 2018 | `houston18` |
| Houston 2018 (20 classes) | `houston18_20class` |
| Salinas | `salinas` |
| Indian Pines | `indiana` |
| WHU-Hi-HongHu | `honghu` |
| WHU-Hi-HanChuan | `hanchuan` |
| WHU-Hi-LongKou | `longkou` |

Place dataset `.mat` files under `./dataset/`. WHU datasets go under `./dataset/WHU/`.

Links:
https://rsidea.whu.edu.cn/resource_WHUHi_sharing.htm
https://ieee-dataport.org/documents/hyperspectral-dataset-0
https://zenodo.org/records/15771735
https://machinelearning.ee.uh.edu/2018-ieee-grss-data-fusion-challenge-fusion-of-multispectral-lidar-and-hyperspectral-data/
https://machinelearning.ee.uh.edu/2013-ieee-grss-data-fusion-contest/


## Run an experiment

Use Python 3.12 and install PyTorch for your hardware. From the repository root run

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python main.py --help
python main.py --dataset pavia --image dataset/PaviaU.mat --gt dataset/PaviaU_gt.mat --save_maps
python benchmark.py pavia
python benchmark.py pavia --disjoint
python benchmark.py houston
```

The benchmark runs five seeds (0–4) for 50 epochs each. The single-run CLI uses the same training defaults. Following [Section III.A of the preprint](https://arxiv.org/pdf/2607.15639#page=3), the model uses three transformer blocks, a 64-dimensional embedding, four heads and an MLP ratio of 2. Training uses batches of 32, learning rate 0.0003, weight decay 0.01 and gradient clipping at norm 1.0.

These settings have been checked independently of benchmark accuracy. Published scores have not been reverified with this revision. Earlier two-block checkpoints remain loadable with the helper below. Use `--save_path` to change the output root. Deterministic mode can raise an error for unsupported operations. Results can vary across hardware and software versions.

## Data and evaluation

- Supply a real-valued H × W × bands image and an aligned H × W integer mask, with zero for background. Prefer one array per MAT file. Use `--image` and `--gt` for custom paths.
- Houston 2013 requires Houston13.mat, Houston13_7gt.mat and Houston13_7gt_test.mat under dataset/. Override the two masks with `--houston_train_gt` and `--houston_test_gt`. Check their provenance separately. The code verifies dimensions, labels and center separation.
- Other datasets use up to `--train_samples` centers per class (default 200). Same-class training centers are spaced by more than two pixels in Chebyshev distance. The remaining labeled centers form the test set. Training and test patches can share pixels.
- For a separate sensitivity analysis, `--disjoint` excludes test centers within Chebyshev distance four of any training center for 5 × 5 patches. It preserves training centers and stops if a test class disappears. Report this subset separately with sample counts. Spatial correlation can remain.
- Fit a global min and max on the training patches only. Train with AdamW, linear warmup for the first floor(0.1 × steps) steps, cosine decay and cross-entropy with label smoothing of 0.1. Fix the epoch count before testing. Only the final model is evaluated.
- OA is overall accuracy. AA averages class recalls. Precision, recall and F1 are support-weighted. The summary uses population standard deviation across runs. Timing uses median batch forward time per sample after warmup on the first test batch. THOP estimates use two operations per counted MAC and may omit functional attention operations.

## Outputs

Each invocation creates a unique folder containing config.json and a text summary. Each seed folder includes final.pt, split.npz (row and column coordinates, zero-based encoded labels, original class IDs and normalization bounds), predictions.npz (encoded labels in test order) and metrics.json. The optional last-run map shows evaluated centers only. Data and pretrained weights are not bundled.

Load a locally trained checkpoint in evaluation mode with

```python
import torch
from main import model_from_checkpoint

state = torch.load("final.pt", map_location="cpu", weights_only=True)
model = model_from_checkpoint(state)
```
