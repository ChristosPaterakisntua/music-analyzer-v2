# Music Analyzer v2 — Ablation Study & Dataset Audit

## 1. Training Summary

#### Model 0
![model 0 train summary](../assets/model%200%20train%20summary.webp)

#### Model 1
![model 1 train summary](../assets/model%201%20train%20summary.webp)

#### Model 2
![model 2 train summary](../assets/model%202%20train%20summary.webp)

## 1. Architecture Ablation Results (v1 Labels)

All three architectures were trained on the initial MTG-Jamendo label mapping using early stopping on validation loss, while keeping the test split strictly held out.

| Model | Best / Total Epochs | Train / Val Loss (Best Ep) | Train / Val Genre F1 (Best Ep) | Train / Val Feeling F1 (Best Ep) | Peak Val F1 (Genre / Feeling) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MusicAnalyzerModel0`** (CNN1 + BiGRU + Scalars) | 6 / 13 | 0.4113 / 0.4502 | 0.5795 / 0.5952 | 0.2719 / 0.2182 | 0.606 / 0.275 |
| **`MusicAnalyzerModel1`** (CNN1 + BiGRU, Audio-Only) | 10 / 17 | 0.4074 / 0.4454 | 0.5868 / 0.6071 | 0.2548 / 0.2169 | 0.616 / 0.286 |
| **`MusicAnalyzerModel2`** (CNN2 4-Bands + BiGRU Pool + MLPHeads) | 8 / 15 | 0.3851 / **0.4248** | 0.6431 / 0.6027 | 0.2877 / 0.1757 | **0.638** / 0.282 |

### Key Findings

* **Track-level scalar features accelerated overfitting (`Model 0` vs. `Model 1`):** Removing the 38 scalar features reduced best validation loss (`0.4454` vs. `0.4502`), improved validation genre F1 (`0.6071` vs. `0.5952`), and delayed overfitting from epoch 6 to epoch 10, indicating that the aggregated scalar statistics acted as training shortcuts rather than generalizable features.
* **Spectrogram frequency preservation and sequence pooling improved representations (`Model 2` vs. `Model 1`):** Retaining four frequency bands via `AdaptiveAvgPool2d((4, 1))`, replacing single-edge BiGRU hidden states with masked mean + max pooling, and separating task projections into independent `MLPHead` modules lowered best validation loss by `0.0206` (`0.4248`) and raised peak validation genre F1 to `0.638`.
* **Loss vs. F1 divergence and regularization headroom:** Beyond epoch 8 in `Model 2`, validation F1 continued climbing (`0.638` genre, `0.282` feeling) even as validation BCE loss rose (`0.4248` to `0.449`), driven by higher-confidence logits penalized on noisy feeling annotations. With training F1 reaching `0.728` (genre) and `0.466` (feeling) by epoch 15, `Model 2` has sufficient capacity to benefit from stronger regularization (`dropout = 0.3`, `weight_decay = 1e-4`).

---

## 2. Dataset & Label Taxonomy Bottlenecks

Auditing the raw MTG-Jamendo tag frequencies against `create_labels.py` revealed that the primary ceiling on `feeling_f1` (~0.28) stemmed from label construction rather than model capacity:

* **Inactive ("dead") output classes:** `"nostalgic"`, `"tense"`, and `"aggressive"` were mapped to empty sets (`set()`), leaving 3 of the 14 feeling outputs with zero positive samples across all splits despite hundreds of relevant tracks (`drama`, `dramatic`, `trailer`, `action`, `powerful`, `heavy`, `retro`, `ballad`).
* **Overly restrictive 1-to-1 feeling mappings:** Mapping each active feeling to a single exact keyword discarded frequent synonymous tags (e.g., `inspiring`, `love`, `positive`, `meditative`, `upbeat`), dropping valid tracks and creating label noise between acoustically similar songs.
* **Genre coverage gaps and outliers:** High-volume tags such as `easylistening` (2,972 train tracks), `alternative` (2,225), and `indie` (1,514) were omitted, while ambiguous tags like `psychedelic` risked introducing electronic outliers into rock.

---

## 3. Action Plan (v2 Dataset Pipeline)

1. **Regenerate `labels.json` and incremental `.npz` features:** Apply the updated taxonomy in `create_labels.py` (18 cohesive genres including `hip-hop/rap` and `easy listening`; 13 active feelings with `calm/relaxing` merged and all dead classes populated) and extract `.npz` files only for newly added track IDs.
2. **Re-train `MusicAnalyzerModel2` (`dropout = 0.3`):** Benchmark the exact same top-performing architecture on the cleaned v2 labels to quantify the direct F1 improvement from improved supervision, keeping the test set untouched. Optionally, retrain model 1.
3. **Optionally create and evaluate `MusicAnalyzerModel3` (Hybrid):** Combine `Model 2` with the corrected scalar `MLPBlock` to verify whether track-level scalar features provide complementary signal once paired with cleaner labels and stronger acoustic representations.