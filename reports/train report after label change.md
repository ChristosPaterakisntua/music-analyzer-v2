# Training Evaluation & Regularization Report: `MusicAnalyzerModel2`

## 1. Training Summary

![training summary](../assets/model%202%20training%20summary%20after%20label%20change.webp)

## 1. Executive Summary
A comparative evaluation was conducted between `model_2_0` (trained on initial v1 labels) and `model_2` (trained on expanded v2 labels). While `model_2` exhibits higher absolute loss values, this reflects increased label density and task complexity rather than performance degradation. Notably, **Feeling F1 improved by +36% relative** on the validation set. However, divergence between training and validation curves after Epoch 10 confirms overfitting, motivating the structural regularization updates implemented in `models_2.py`.

---

## 2. Quantitative Comparison (Best Validation Loss Checkpoint)

| Metric | `model_2_0` (v1 Labels — Ep 8) | `model_2` (v2 Labels — Ep 10) | Delta (Validation) |
| :--- | :---: | :---: | :---: |
| **Train / Val Loss** | `0.3851` / `0.4248` | `0.4632` / `0.5327` | `+0.1079` (non-comparable scale) |
| **Train / Val Genre F1** | `0.6431` / `0.6027` | `0.6365` / `0.5685` | `-0.0342` (peaked at `0.592` in Ep 16) |
| **Train / Val Feeling F1** | `0.2877` / `0.1757` | `0.3647` / `0.2389` | **`+0.0632` (+36.0% relative)** |

---

## 3. Key Diagnostic Findings

### A. Overfitting & Logit Overconfidence
* **Training Divergence:** In `model_2`, training loss decreases steadily from `0.625` to `0.400` (Epoch 17), whereas validation loss reaches its minimum at Epoch 10 (`0.5327`) before rising to `0.563`. The network possesses sufficient capacity to extract acoustic features but begins memorizing training-set noise after Epoch 10.
* **Loss vs. F1 Decoupling:** Validation Genre F1 (`~0.592`) and Feeling F1 (`~0.285`) continue rising through Epoch 16 even as validation loss increases. As the network becomes overconfident, larger logit magnitudes push borderline true positives past the `0.5` classification threshold (improving F1), while false positives incur exponential penalties under `BCEWithLogitsLoss` (degrading validation loss and triggering early stopping).
* **Irreducible Label Noise:** Because user-annotated emotion tags in MTG-Jamendo contain inherent subjectivity, validation loss is bounded by an irreducible error floor and is not expected to match the `0.40` training loss.

### B. Impact of Label Restructuring (v1 vs. v2)
Direct numerical comparison of raw loss and Genre F1 across label versions is invalid due to changes in the underlying target distribution:
1. **Substantial Gain in Emotion Recognition:** `model_2` predicts all **13 active feeling classes** (eliminating 3 previously empty classes from v1 that artificially lowered average loss) and achieves a +36% relative improvement in validation Feeling F1 at the best checkpoint.
2. **Higher Baseline BCE Loss:** Grouping synonymous tags in v2 increased positive label density per track. A higher ratio of positive targets (`1`s) mathematically raises baseline binary cross-entropy loss even for an equally well-calibrated classifier.
3. **Broader Genre Hierarchy & Harder Samples:** Consolidating sub-genres (e.g., mapping 26 sub-tags into `electronic` and 13 into `rock`) requires the model to infer hierarchical relationships when annotators provide only narrow tags. Additionally, v2 incorporates ~8,457 previously excluded tracks that represent more acoustically ambiguous boundary cases.

---

## 4. Next Steps: Regularization Strategy
To curb logit overconfidence and delay overfitting without altering optimizer dynamics (`AdamW` in `train.py` remains unchanged), the following targeted regularization updates in `models_2.py` are ready for the next training run:
* **Bottleneck Dropout (`p = 0.35`):** Applied prior to the `SegmentCNN2` linear projection (`1024 -> 256`) and prior to both task-specific `MLPHead` modules (`512 -> 128`).
* **Spatial Channel Regularization:** `Dropout2d(0.1)` added to the two deepest `ConvBlock2` layers (`128` and `256` channels) to prevent reliance on narrow-band spectral memorization.
* **Head Capacity Reduction:** Reduced `MLPHead` hidden dimension from `256` to `128`.