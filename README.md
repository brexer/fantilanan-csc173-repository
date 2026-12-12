# Lighting-Robust Foundation Shade Matching from a Single Face Photo
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Bryle Jared Fantilanan, 2023-0044
**Semester:** [e.g., AY 2026-2027 Sem 1]  
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)](https://pytorch.org)

## Abstract
Shoppers who buy foundation online cannot test shades on their skin, and a phone photo is an unreliable guide
because lighting and camera settings change how skin looks. This project estimates a person's skin color from one
face photo with a model trained to ignore those changes, then shortlists the 5 closest shades from a catalog of
6,706 foundations from 106 brands. Because no public dataset labels the right shade for a face, we train without
shade labels: 3,000 FFHQ faces are re-lit with random color casts, exposure, tone-curve and uneven-light shifts, and
an ImageNet-pretrained MobileNetV3-Small is fine-tuned to recover the original photo's skin color in CIE L\*a\*b\*.
We test on MST-E, about 1,500 photos of 19 consenting people with expert Monk Skin Tone labels and well-lit /
poorly-lit tags, which is never used for training. <!--R:abstract-->[Results sentence filled automatically by scripts/fill_results.py after the Colab run.]<!--/R:abstract--> We also show that the shade catalog is concentrated around medium tones, with
19 shades nearest Monk level 9 and none nearest level 10.

## Table of Contents
- [Lighting-Robust Foundation Shade Matching from a Single Face Photo](#lighting-robust-foundation-shade-matching-from-a-single-face-photo)
  - [Abstract](#abstract)
  - [Table of Contents](#table-of-contents)
  - [Introduction](#introduction)
    - [Problem Statement](#problem-statement)
    - [Objectives](#objectives)
  - [Related Work](#related-work)
  - [Methodology](#methodology)
    - [Dataset](#dataset)
    - [Architecture](#architecture)
    - [Training Code Snippet](#training-code-snippet)
  - [Experiments \& Results](#experiments--results)
    - [Metrics](#metrics)
    - [Demo](#demo)
  - [Discussion](#discussion)
  - [Ethical Considerations](#ethical-considerations)
  - [Conclusion](#conclusion)
  - [Installation](#installation)
  - [References](#references)

## Introduction
### Problem Statement
Foundation must match skin closely, and brands offer dozens of shades per product line, so buying online without
testing often means a wrong shade. A selfie could shortlist candidates, but skin color in a photo depends heavily on
lighting and camera processing: in our own early test, simply darkening one photo changed every recommended shade.
A useful system must give the same answer for the same person under different lighting. [ADD local context if
required, e.g. online beauty shopping in Iligan / the Philippines.]

### Objectives
- Fine-tune a deep CNN that predicts skin color (CIE L\*a\*b\*) from a face photo and is robust to lighting and
  camera color shifts.
- Beat simple baselines on Monk Skin Tone accuracy and on stability between well-lit and poorly-lit photos.
- Turn the predicted skin color into a top-5 foundation shortlist with CIEDE2000 color difference.

![Problem Demo](images/demo_example.png)
*Green: skin patches. Bottom strip: estimated skin color, nearest Monk swatch, top-5 shades. Photo: NASA, public
domain (scikit-image sample).*

## Related Work
- **Foundation color from images.** Mao et al. [1] predict how a foundation will look on skin from calibrated
  selfies taken with a color checker under lab lighting. Afshar et al. [2] (Amazon) show that poor lighting hurts
  shade recommendation and train a classifier to reject badly lit photos, using relit faces for training.
- **Skin tone scales and estimation.** The Monk Skin Tone scale was found more inclusive than Fitzpatrick in a
  2,214-person survey [3]; MST-E and its crowd annotations show how much humans disagree on skin tone [4].
  Automated skin-tone estimators measure color from cheek and forehead patches [5][6], and lighting–skin ambiguity
  biases estimates toward lighter skin [7]. Human ratings also differ from colorimeter measurements [8].
- **Color constancy.** Gray-world and learned methods estimate the scene light [9]; Afifi et al. [10] correct wrong
  white balance using synthetic re-rendered training pairs, which motivates our simulated shifts.
- **Gap.** Prior shade-matching work needs calibrated capture [1] or only rejects bad photos [2]. We train a
  lightweight CNN without any shade or skin-tone labels to make the estimate itself robust to lighting, and we
  evaluate that robustness on real well-lit vs poorly-lit photos of the same people.

## Methodology
### Dataset
- **Training:** FFHQ [11], 128x128 thumbnails via Hugging Face (`nuwandaa/ffhq128`), first 3,000 faces where
  a face is detected. Each face gives a target (skin color of the original photo) and random re-lit inputs.
- **Validation:** 20% of FFHQ faces, split by face (no face appears in both); used for model and epoch selection.
- **Test:** MST-E [4], evaluation only (license forbids training). Videos, masked faces and photos without a
  detected face are dropped and counted. <!--R:testcount-->[X] usable photos of 19 people<!--/R:testcount-->. Color differences use CIEDE2000 [15].
- **Shade catalog:** The Pudding / TidyTuesday `allShades.csv` [12]: 6,816 rows, 6,706 after dropping 33 swatches
  whose stored color is page background or not a skin color.
- **Preprocessing:** MediaPipe Face Landmarker [13] (478 points); skin target = median L\*a\*b\* of forehead and
  cheek pixels, trimmed to the 10th–90th lightness percentile; 128x128 face crop (1.4x the landmark box);
  ImageNet normalization.
- **Augmentation (lighting simulation):** in linear RGB: warm/cool and green/magenta gains, exposure x0.45–1.6,
  gamma 0.8–1.25, linear light gradient up to ±25%; plus horizontal flip. Applied fresh each time a face is drawn.

### Architecture
![Model Diagram](images/architecture.png)
- **Pipeline:** photo → face landmarks → face crop → MobileNetV3-Small → L\*a\*b\* → nearest Monk level (CIEDE2000
  to the 10 Monk swatches) and top-5 catalog shades (CIEDE2000, max one shade per product line).
- **Backbone:** MobileNetV3-Small [16], ImageNet-pretrained (torchvision), all layers fine-tuned.
- **Head:** final linear layer replaced with 3 outputs (normalized L\*, a\*, b\*).
- **Baselines:** B0 raw skin color; B1 gray-world corrected skin color; Ridge regression and gradient-boosted trees
  on 31 color features (skin percentiles, eye-white color, background and whole-image color); B2 constant Monk level.

| Parameter | Value |
|-----------|-------|
| Input size | 128 x 128 |
| Batch Size | 64 |
| Learning Rate | 0.001 (cosine decay) |
| Epochs | 20 (best epoch kept by validation CIEDE2000) |
| Optimizer | AdamW, weight decay 1e-4 |
| Loss | MSE on normalized L\*a\*b\* |
| Random seed | 42 |

### Training Code Snippet
```python
# shade_matcher/cnn.py (excerpt)
model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 3)   # predict L*, a*, b*
train_ds = ShiftedFaces(crops, skin_targets, y_mean, y_std, train=True)  # new lighting shift each draw
model, hist = train(model, train_ds, val_ds, y_mean, y_std, device, epochs=20)
```

## Experiments & Results
### Metrics
FFHQ validation (mean CIEDE2000 between predicted and original skin color; lower is better):

<!--R:val-->
[filled by scripts/fill_results.py]
<!--/R:val-->

MST-E test (averaged over 19 people, 95% bootstrap CI in the notebook output):

<!--R:mste-->
[filled by scripts/fill_results.py]
<!--/R:mste-->

![Training Curve](images/training_curve.png)
![MST-E Results](images/mste_results.png)

### Demo
![Detection Demo](images/demo_example.png)
[Video: [CSC173_YourLastName_Final.mp4](demo/CSC173_YourLastName_Final.mp4)]

## Discussion
- **Strengths:**<!--R:strengths--> [filled by scripts/fill_results.py]<!--/R:strengths-->
- **Limitations:**
  - No measured ground truth: there is no colorimeter reading of anyone's skin and no label that a shade looks right.
  - The training target is the original FFHQ photo's skin color, which has its own lighting.
  - Simulated vs real lighting: training uses simulated shifts, testing uses real ones.
  - 19 test people (Monk 7 and 10 have one person each); MST labels are coarse and subjective (crowd raters match
    the expert exactly on only 27.8% of photos).
  - Catalog colors are website swatch colors, not foundation measured on skin. Undertone is not modeled.
- **Insights:**<!--R:insights--> [filled by scripts/fill_results.py]<!--/R:insights-->

## Ethical Considerations
- **Bias:** The catalog is concentrated around medium tones (3,388 shades nearest Monk 5, 19 nearest Monk 9,
  none nearest Monk 10), so darker-skinned shoppers get larger gaps to the nearest shade regardless of the model.
  FFHQ is skewed toward lighter skin; we report results per person and per Monk level so gaps are visible.
- **Privacy:** We collect no new photos and store no user images. Training uses FFHQ (public Flickr photos under
  Creative Commons / public-domain licenses; its terms forbid face-recognition use, and this project does no
  identification). Testing uses MST-E, whose subjects consented to release for research and evaluation; its
  images are not redistributed in this repo. The demo processes a photo locally and keeps only color values.
- **Misuse:** Skin-tone estimates could be misused to sort or profile people. The model outputs only a color and a
  shade list, never identity, and should not be used for any decision about a person.

## Conclusion
<!--R:conclusion-->[filled by scripts/fill_results.py]<!--/R:conclusion-->Future directions: (1) test against colorimeter-measured skin color (e.g. the
CHROMA-FIT dataset [14]); (2) model undertone, not just tone; (3) run on-device in a shopping app with a
photo-quality check before matching.

## Installation
1. Clone repo: `git clone https://github.com/[yourusername]/[your-csc173-repository].git`
2. Install deps: `pip install -r requirements.txt`
3. Download data and face model: `python scripts/download_data.py`
4. Demo on your own photo: `python scripts/demo.py my_face.jpg`
5. Train and evaluate: open `notebooks/train_and_evaluate.ipynb` in Google Colab (T4 GPU) with `mst-e_data.zip`
   in a Drive folder `shade-matcher/`, then Run all. Results and the trained model are saved to
   `shade-matcher/results/` in Drive. Copy `dataset_sample.png`, `training_curve.png` and `mste_results.png` into
   `images/`.

On a headless Linux server MediaPipe also needs `libegl1`.

**requirements.txt:**
mediapipe, opencv-python-headless, numpy, pandas, scikit-image, scikit-learn, torch>=2.0, torchvision, datasets, matplotlib

**Repository layout:**
```
shade_matcher/  colors.py shades.py skin.py regions.py features.py augment.py cnn.py pipeline.py match.py
notebooks/      eda.ipynb  train_and_evaluate.ipynb
scripts/        download_data.py  demo.py  evaluate.py
docs/           proposal.md  progress.md
images/         figures for this README
```

## References
[1] Y. Mao, C. Merkle, and J. Allebach, "A color image analysis tool to help users choose a makeup foundation color," in *Proc. IS&T Electronic Imaging: Color Imaging*, 2022, doi: 10.2352/EI.2022.34.15.COLOR-373.  
[2] P. Afshar, J. Yeon, A. Levitskyy, R. Suresh, and A. Banitalebi-Dehkordi, "Improving the accuracy of beauty product recommendations by assessing face illumination quality," arXiv:2309.04022, 2023.  
[3] S. Ricco, C. Heldreth, C. Schumann, E. Monk, and X. Eyee, "Which skin tone measures are the most inclusive? An investigation of skin tone measures for machine learning," *ACM J. Responsible Computing*, 2024.  
[4] C. Schumann, G. O. Olanubi, A. Wright, E. Monk, C. Heldreth, and S. Ricco, "Consensus and subjectivity of skin tone annotation for ML fairness," in *NeurIPS Datasets and Benchmarks*, 2023, arXiv:2305.09073.  
[5] K. S. Krishnapriya, M. C. King, and K. W. Bowyer, "Analysis of manual and automated skin tone assignments for face recognition applications," arXiv:2104.14685, 2021.  
[6] K. Bahmani, R. Plesh, C. Sahu, M. Banavar, and S. Schuckers, "SREDS: A dichromatic separation based measure of skin color," arXiv:2104.02926, 2021.  
[7] H. Feng, T. Bolkart, J. Tesch, M. J. Black, and V. Abrevaya, "Towards racially unbiased skin tone estimation via scene disambiguation," arXiv:2205.03962, 2022.  
[8] C. M. Cook et al., "Colorimetric skin tone scale for improved accuracy and reduced perceptual bias of human skin tone annotations," arXiv:2410.21005, 2024.  
[9] Y. Hu, B. Wang, and S. Lin, "FC4: Fully convolutional color constancy with confidence-weighted pooling," in *Proc. CVPR*, 2017, doi: 10.1109/CVPR.2017.43.  
[10] M. Afifi, B. Price, S. Cohen, and M. S. Brown, "When color constancy goes wrong: Correcting improperly white-balanced images," in *Proc. CVPR*, 2019, pp. 1535–1544.  
[11] T. Karras, S. Laine, and T. Aila, "A style-based generator architecture for generative adversarial networks," in *Proc. CVPR*, 2019, arXiv:1812.04948.  
[12] The Pudding, "The Naked Truth" foundation shade data, 2021, via TidyTuesday 2021-03-30 (MIT license).  
[13] Y. Kartynnik, A. Ablavatski, I. Grishchenko, and M. Grundmann, "Real-time facial surface geometry from monocular video on mobile GPUs," arXiv:1907.06724, 2019.  
[14] Pangelinan et al., "The CHROMA-FIT dataset: Characterizing human ranges of melanin for increased tone-awareness," in *Proc. WACV Workshops*, 2024.  
[15] G. Sharma, W. Wu, and E. N. Dalal, "The CIEDE2000 color-difference formula: Implementation notes, supplementary test data, and mathematical observations," *Color Res. Appl.*, vol. 30, no. 1, pp. 21–30, 2005.  
[16] A. Howard, M. Sandler, G. Chu, et al., "Searching for MobileNetV3," arXiv:1905.02244, 2019.

