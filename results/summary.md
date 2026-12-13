- train faces: 3000, rows: 15000, best tabular model on validation: gbr
- CNN: device cuda, epochs 20, best epoch 12 (val mean dE 6.70)
- MST-E: label rows 1546, dropped video 36, masked 153, photos processed 1333, usable 1266, no face 67
- B2 constant level: 6

Validation (FFHQ, mean CIEDE2000):
                 val_mean_dE_all  val_mean_dE_shifted
B0_raw                      8.45                10.56
B1_grayworld               15.01                15.73
ridge                       5.21                 5.51
gbr                         4.94                 5.34
cnn_mobilenetv3             6.70                 6.70

MST-E (macro over subjects, 95% bootstrap CI over subjects):
         method  images  subjects  exact     exact_ci  within1   within1_ci   mae       mae_ci  light_shift_dE light_shift_dE_ci  top5_overlap top5_overlap_ci  spread_dE   spread_dE_ci
         B0_raw    1266        19  0.125 [0.06, 0.20]    0.332 [0.20, 0.48] 2.729 [2.03, 3.43]          27.646    [23.91, 31.29]         0.000    [0.00, 0.00]     11.681 [10.64, 12.76]
   B1_grayworld    1266        19  0.133 [0.06, 0.22]    0.361 [0.23, 0.50] 2.689 [2.00, 3.40]          27.397    [23.47, 31.17]         0.011    [0.00, 0.03]     11.643 [10.38, 12.93]
            gbr    1266        19  0.141 [0.06, 0.24]    0.348 [0.19, 0.52] 2.567 [1.84, 3.29]          21.253    [18.17, 24.27]         0.000    [0.00, 0.00]      9.611  [8.69, 10.66]
          ridge    1266        19  0.144 [0.06, 0.24]    0.338 [0.18, 0.51] 2.635 [1.88, 3.37]          20.817    [17.21, 24.20]         0.000    [0.00, 0.00]      9.260  [8.28, 10.26]
cnn_mobilenetv3    1266        19  0.120 [0.04, 0.22]    0.328 [0.18, 0.49] 2.598 [1.88, 3.35]          15.962    [13.59, 18.30]         0.000    [0.00, 0.00]      7.779   [7.05, 8.45]
    B2_constant    1266        19  0.105 [0.00, 0.26]    0.263 [0.11, 0.47] 2.579 [1.89, 3.26]             NaN               NaN           NaN             NaN        NaN            NaN