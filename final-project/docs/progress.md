# CSC173 Deep Computer Vision Project Progress Report
**Student:** Bryle Jared Fantilanan, 2023-0044
**Date:** 12/13/26
**Repository:** https://github.com/brexer/fantilanan-csc173-repository/tree/main/final-project

## 📊 Current Status
<!--R:status-->
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 3000 FFHQ faces (2400 train / 600 validation); MST-E 1266 usable test photos |
| Initial Training | ✅ Completed | MobileNetV3-Small, 20 epochs on cuda, best epoch 12 |
| Baseline Evaluation | ✅ Completed | Raw, gray-world, Ridge, boosted trees, constant level |
| Model Fine-tuning | ⏳ Partial | Best epoch selected on FFHQ validation; learning rate and shift strength not yet tuned |
| Demo | ✅ Completed | `scripts/demo.py --cnn` on new photos under 4 lighting conditions; video recorded |
<!--/R:status-->

## 1. Dataset Progress
<!--R:counts-->
- **Total images:** 3000 FFHQ training faces x 5 versions each; MST-E test photos: 1266 usable of 1333 (dropped 36 video rows, 153 masked, 67 with no detected face).
<!--/R:counts-->
- **Train/Val/Test split:** FFHQ faces 80% / 20% train/validation (2400 / 600 faces), split by face; MST-E (19 people) is the test set,
  never used for training or tuning.
- **Targets:** skin color in CIE L\*a\*b\* (regression); evaluated as 10 Monk Skin Tone levels.
- **Preprocessing applied:** MediaPipe face landmarks, 128x128 face crop, ImageNet normalization; augmentation =
  random color cast, exposure, tone curve, uneven lighting, horizontal flip.
- **Dataset facts from EDA:** MST-E has one expert label per person, all 10 levels present (1–3 people per level);
  881 well-lit and 607 poorly-lit photos; crowd raters match the expert label within one level on 87.2% of photos.
  The shade catalog has 3,388 shades nearest MST 5 but only 19 near MST 9 and none near MST 10.

**Sample data preview:**
![Dataset Sample](../images/dataset_sample.png)

## 2. Training Progress

**Training Curves**
![Training Curve](../images/training_curve.png)

**FFHQ validation (mean CIEDE2000 to the original skin color; lower is better):**
<!--R:val-->
| Model | All validation images | Shifted images only |
|-------|-------|-------|
| B0 raw skin color | 8.45 | 10.56 |
| B1 gray-world | 15.01 | 15.73 |
| Ridge (color features) | 5.21 | 5.51 |
| Gradient-boosted trees | 4.94 | 5.34 |
| **MobileNetV3-Small (ours)** | 6.70 | 6.70 |
<!--/R:val-->

**MST-E test (19 people, macro-averaged; light shift = CIEDE2000 between a person's well-lit and poorly-lit estimates, lower is more stable):**

| Model | Exact MST | Within 1 level | MAE (levels) | Light shift ΔE |
|-------|-----------|----------------|--------------|----------------|
| B0 raw skin color | 0.125 | 0.332 | 2.73 | 27.65 |
| B1 gray-world | 0.133 | 0.361 | 2.69 | 27.40 |
| Ridge (color features) | 0.144 | 0.338 | 2.64 | 20.82 |
| Gradient-boosted trees | 0.138 | 0.349 | 2.57 | 21.43 |
| **MobileNetV3-Small (ours)** | 0.131 | 0.317 | 2.59 | **17.63** |
| B2 constant level | 0.105 | 0.263 | 2.58 | – |

![MST-E Results](../images/mste_results.png)

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| No dataset labels the right shade for a face | ✅ Fixed | Reframed as skin-color regression + nearest-shade lookup, evaluated with Monk Skin Tone labels |
| MST-E license forbids training | ✅ Fixed | Self-supervised training on FFHQ with simulated lighting; MST-E for testing only |
| 33 catalog swatches had wrong colors (page background, e.g. "Deep Mahogany" stored as near-white) | ✅ Fixed | Dropped swatches with chroma < 4 or non-skin hue |
| MST-E label file column names differed from its paper | ✅ Fixed | Column detection by content |
| Gray-world correction fails when a large colored object fills the frame | ✅ Documented | Kept as a baseline; the learned model also sees eye-white and background color |
| CNN predictions lean toward mid skin tones; strong colored light still shifts results | ✅ Documented | Reported in README limitations; CNN is most stable across lighting but not the most accurate on exact level |
| Only 19 test people | ⏳ Ongoing | Per-person results with bootstrap confidence intervals |

## 4. Next Steps
- [x] Complete training run in Colab and record validation and MST-E results
- [ ] Tune learning rate / shift strength on FFHQ validation only (epoch already selected by validation: best epoch 12)
- [x] Baseline comparison table on MST-E (accuracy and lighting stability)
- [x] Record 5-min demo video
- [x] Write complete README.md with results
