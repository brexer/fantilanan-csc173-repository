# CSC173 Deep Computer Vision Project Progress Report
**Student:** Bryle Jared Fantilanan, 2023-0044
**Date:** 12/13/26
**Repository:** https://github.com/brexer/foundation-shade-matcher

## 📊 Current Statu
<!--R:status-->
[filled by scripts/fill_results.py]
<!--/R:status-->

## 1. Dataset Progress
<!--R:counts-->[filled by scripts/fill_results.py]<!--/R:counts-->
- **Train/Val/Test split:** FFHQ faces 80% / 20% train/validation, split by face; MST-E (19 people) is the test set,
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

**Training Curves (so far)**
![Training Curve](../images/training_curve.png)

**Current Metrics (FFHQ validation, mean CIEDE2000 to the original skin color; lower is better):**
<!--R:val-->
[filled by scripts/fill_results.py]
<!--/R:val-->

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| No dataset labels the right shade for a face | ✅ Fixed | Reframed as skin-color regression + nearest-shade lookup, evaluated with Monk Skin Tone labels |
| MST-E license forbids training | ✅ Fixed | Self-supervised training on FFHQ with simulated lighting; MST-E for testing only |
| 33 catalog swatches had wrong colors (page background, e.g. "Deep Mahogany" stored as near-white) | ✅ Fixed | Dropped swatches with chroma < 4 or non-skin hue |
| MST-E label file column names differed from its paper | ✅ Fixed | Column detection by content |
| Gray-world correction fails when a large colored object fills the frame | ✅ Documented | Kept as a baseline; the learned model also sees eye-white and background color |
| Only 19 test people | ⏳ Ongoing | Per-person results with bootstrap confidence intervals |

## 4. Next Steps (Before Final Submission)
- [ ] Complete training run in Colab and record validation and MST-E results
- [ ] Tune epochs / learning rate / shift strength on FFHQ validation only
- [ ] Baseline comparison table on MST-E (accuracy and lighting stability)
- [ ] Record 5-min demo video
- [ ] Write complete README.md with results
