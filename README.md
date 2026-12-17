# Smile Detection with LBP and HOG Features

A binary smile classification project on the *CelebA* dataset using *Local Binary Patterns (LBP)* and *Histogram of Oriented Gradients (HOG)* feature descriptors with a Support Vector Machine (LinearSVC) classifier, including an evaluation of mouth crop ratios (0.22, 0.35, 0.48).

## Experimental Results

### 1. LBP vs. HOG Comparison (Crop Ratio = 0.35)
- *LBP:* Accuracy = 0.8460, AUC = 0.9250
- *HOG:* Accuracy = 0.8695, AUC = 0.9436

### 2. Effect of Mouth Crop Size (LBP)
- *Crop Ratio 0.22:* Accuracy = 0.8835
- *Crop Ratio 0.35:* Accuracy = 0.8460
- *Crop Ratio 0.48:* Accuracy = 0.8050

## Generated Outputs
- roc_curve.png: ROC curve comparison between LBP and HOG.
- crop_size_effect.png: Impact of mouth crop ratio on LBP accuracy.
- robustness_results.csv: Detailed evaluation metrics and robustness results.
