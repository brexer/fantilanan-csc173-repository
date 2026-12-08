# CSC173 Deep Computer Vision Project Proposal
**Student:** Bryle Jared R. Fantilanan, 2023-0044  
**Date:** 12/8/2026

## 1. Project Title
Lighting-Robust Foundation Shade Matching from a Single Face Photo

## 2. Problem Statement
Shoppers who buy foundation online cannot test shades on their skin, and brands sell thousands of shades, so wrong
purchases and returns are common. A phone photo could narrow the choice, but the skin color in a photo changes a lot
with lighting and camera settings, so the same person can get different recommendations from two selfies.
This project trains a deep model to estimate skin color in a way that holds up under different lighting, then
shortlists the 5 closest shades from a catalog of 6,706 foundations.

## 3. Objectives
- Fine-tune a deep CNN (MobileNetV3-Small) that predicts a person's skin color (CIE L\*a\*b\*) from a face photo,
  trained to ignore simulated lighting and camera color shifts.
- Implement the full pipeline: face landmark detection, skin-region extraction, lighting simulation, training with a
  validation split by face, and evaluation on an independent test set.
- Beat simple baselines (no correction, gray-world correction, color-feature regression) on Monk Skin Tone accuracy
  and on stability between well-lit and poorly-lit photos of the same person.
- Recommend the top-5 nearest catalog shades by CIEDE2000 color difference.

## 4. Dataset Plan
- **Training faces:** FFHQ (NVIDIA), 128x128 thumbnails via the Hugging Face mirror `nuwandaa/ffhq128`
  (70,000 faces available; 3,000 used). License CC BY-NC-SA 4.0. No labels needed: the target is the skin color of
  the original photo, and the inputs are copies with simulated lighting shifts.
- **Test faces:** MST-E (Google), about 1,500 photos of 19 consenting people with an expert Monk Skin Tone label
  (1–10) and a well-lit / poorly-lit tag. Evaluation only; its terms forbid training.
- **Shade catalog:** The Pudding / TidyTuesday 2021-03-30 `allShades.csv`, 6,816 shades (6,706 after cleaning),
  106 brands, MIT license.
- **Classes / outputs:** regression of skin color (L\*, a\*, b\*); mapped to 10 Monk Skin Tone levels for evaluation
  and to the 5 nearest shades for the user.
- **Acquisition:** FFHQ streamed in Colab; MST-E downloaded with a Google account into Google Drive; catalog
  downloaded by script.

## 5. Technical Approach
- **Architecture sketch:** photo → MediaPipe Face Landmarker (478 points) → 128x128 face crop → MobileNetV3-Small
  (ImageNet-pretrained, last layer replaced by a 3-output regression head) → skin L\*a\*b\* → nearest Monk level and
  top-5 shades by CIEDE2000.
- **Training signal:** each training face is re-lit on the fly with random color casts, exposure, tone curve and
  uneven light; the model must output the original photo's skin color.
- **Model:** MobileNetV3-Small fine-tuned (AdamW, cosine schedule, MSE on normalized Lab, best epoch chosen on a
  validation split by face). Baselines: raw skin color, gray-world, Ridge regression and gradient-boosted trees on
  31 color features.
- **Framework:** PyTorch, torchvision, MediaPipe, scikit-learn.
- **Hardware:** Google Colab (T4 GPU).

## 6. Expected Challenges & Mitigations
- **Challenge:** No public dataset labels the right foundation shade for a face.
  **Solution:** Predict skin color instead, evaluate against expert Monk Skin Tone labels, and measure
  recommendation stability across lighting.
- **Challenge:** The labeled test set (MST-E) may not be used for training.
  **Solution:** Self-supervised training on FFHQ with simulated lighting; MST-E used only once for testing.
- **Challenge:** Small test population (19 people).
  **Solution:** Report results per person with bootstrap confidence intervals.
- **Challenge:** Simulated lighting may not match real lighting.
  **Solution:** Test on MST-E's real well-lit vs poorly-lit photos and report the gap.
