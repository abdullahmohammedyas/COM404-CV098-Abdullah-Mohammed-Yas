import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, roc_curve, auc

# ==========================================
# 1. Paths and Dataset Configuration
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(_file)) if "file_" in globals() else "."
IMG_DIR = os.path.join(BASE_DIR, "img_align_celeba")
ATTR_FILE = os.path.join(BASE_DIR, "list_attr_celeba.txt")
ATTR_CSV = os.path.join(BASE_DIR, "list_attr_celeba.csv")
EVAL_CSV = os.path.join(BASE_DIR, "list_eval_partition.txt")
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)
NUM_TRAIN = 10000
NUM_TEST = 2000


# ==========================================
# 2. Load Labels and Official Split
# ==========================================
def load_attr_dataframe():
    if os.path.exists(ATTR_CSV):
        df = pd.read_csv(ATTR_CSV)
        if len(df.columns) == 1:
            df = pd.read_csv(ATTR_CSV, sep=r"\s+", skiprows=1)
        return df[["image_id", "Smiling"]]

    with open(ATTR_FILE, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    header_line = lines[1].split()
    smile_idx = header_line.index("Smiling")

    records = []
    for line in lines[2:]:
        parts = line.split()
        img_name = parts[0]
        if len(parts) == len(header_line) + 1:
            val = int(parts[smile_idx + 1])
        else:
            val = int(parts[smile_idx])
        records.append((img_name, val))

    return pd.DataFrame(records, columns=["image_id", "Smiling"])


def prepare_splits():
    attr_df = load_attr_dataframe()
    attr_df["label"] = (pd.to_numeric(attr_df["Smiling"], errors="coerce") == 1).astype(int)

    if os.path.exists(EVAL_CSV):
        eval_df = pd.read_csv(EVAL_CSV)
        if len(eval_df.columns) == 1:
            eval_df = pd.read_csv(EVAL_CSV, sep=r"\s+", header=None, names=["image_id", "partition"])
        merged = pd.merge(attr_df[["image_id", "label"]], eval_df[["image_id", "partition"]], on="image_id")
        train_df = merged[merged["partition"] == 0].head(NUM_TRAIN).reset_index(drop=True)
        test_df = merged[merged["partition"] == 2].head(NUM_TEST).reset_index(drop=True)
        if len(train_df) == NUM_TRAIN and len(test_df) == NUM_TEST:
            return train_df, test_df

    train_df = attr_df.iloc[:NUM_TRAIN].reset_index(drop=True)
    test_df = attr_df.iloc[NUM_TRAIN:NUM_TRAIN + NUM_TEST].reset_index(drop=True)
    return train_df, test_df


# ==========================================
# 3. Mouth Region Cropping
# ==========================================
def crop_mouth(gray_img, crop_ratio=0.35):
    h, w = gray_img.shape
    mouth_h = max(12, int(h * crop_ratio))
    mouth_w = max(16, int(w * min(0.95, crop_ratio * 1.35)))

    y1 = int(h * 0.60)
    y2 = min(h, y1 + mouth_h)
    cx = w // 2
    x1 = max(0, cx - mouth_w // 2)
    x2 = min(w, cx + mouth_w // 2)
    return gray_img[y1:y2, x1:x2]


# ==========================================
# 4. LBP Grid Histograms and HOG (NumPy + OpenCV)
# ==========================================
def compute_lbp_8_1(gray):
    img = gray.astype(np.float32)
    h, w = img.shape
    center = img[1:-1, 1:-1]

    neighbors = [
        img[0:-2, 0:-2],  # top-left
        img[0:-2, 1:-1],  # top
        img[0:-2, 2:],    # top-right
        img[1:-1, 2:],    # right
        img[2:, 2:],      # bottom-right
        img[2:, 1:-1],    # bottom
        img[2:, 0:-2],    # bottom-left
        img[1:-1, 0:-2],  # left
    ]

    lbp = np.zeros_like(center, dtype=np.uint8)
    for bit_idx, nb in enumerate(neighbors):
        lbp |= ((nb >= center).astype(np.uint8) << bit_idx)
    return lbp


def extract_lbp_grid_features(mouth_crop, grid_size=(4, 4)):
    resized = cv2.resize(mouth_crop, (64, 32))
    lbp = compute_lbp_8_1(resized)

    h, w = lbp.shape
    grid_h, grid_w = grid_size
    dy = max(1, h // grid_h)
    dx = max(1, w // grid_w)

    features = []
    for i in range(grid_h):
        for j in range(grid_w):
            y_start = i * dy
            y_end = h if i == grid_h - 1 else (i + 1) * dy
            x_start = j * dx
            x_end = w if j == grid_w - 1 else (j + 1) * dx

            cell = lbp[y_start:y_end, x_start:x_end]
            hist, _ = np.histogram(cell.ravel(), bins=16, range=(0, 256), density=True)
            features.extend(hist)

    return np.array(features, dtype=np.float32)


def extract_hog_features(mouth_crop):
    resized = cv2.resize(mouth_crop, (64, 32)).astype(np.float32)
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=1)

    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = np.mod(angle, 180.0)  # unsigned gradients [0, 180)

    n_bins = 9
    bin_width = 180.0 / n_bins
    h, w = resized.shape
    cell_h, cell_w = 8, 8  # 4x8 cells grid on 32x64

    features = []
    for y in range(0, h, cell_h):
        for x in range(0, w, cell_w):
            c_ang = angle[y:y + cell_h, x:x + cell_w]
            c_mag = mag[y:y + cell_h, x:x + cell_w]
            hist = np.zeros(n_bins, dtype=np.float32)
            bin_idx = np.minimum((c_ang / bin_width).astype(np.int32), n_bins - 1)
            for b in range(n_bins):
                hist[b] = c_mag[bin_idx == b].sum()
            norm = np.linalg.norm(hist) + 1e-6
            features.extend(hist / norm)

    return np.array(features, dtype=np.float32)


def build_features(df_split, feature_type="lbp", crop_ratio=0.35):
    X, y, img_ids, crops = [], [], [], []
    total = len(df_split)

    for idx, row in df_split.iterrows():
        img_path = os.path.join(IMG_DIR, str(row["image_id"]))
        img = cv2.imread(img_path)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mouth = crop_mouth(gray, crop_ratio=crop_ratio)

        if feature_type == "lbp":
            feat = extract_lbp_grid_features(mouth)
        else:
            feat = extract_hog_features(mouth)

        X.append(feat)
        y.append(int(row["label"]))
        img_ids.append(str(row["image_id"]))
        crops.append(mouth)

        if (idx + 1) % 2500 == 0 or (idx + 1) == total:
            print(f"[{feature_type.upper()} | crop={crop_ratio}] Processed {idx + 1}/{total}")

    return np.array(X), np.array(y), img_ids, crops


# ==========================================
# 5. Linear SVM + Probability Calibration
# ==========================================
def train_eval_svm(X_train, y_train, X_test, y_test):
    base_svm = LinearSVC(C=1.0, random_state=42, max_iter=5000)
    calibrated_clf = CalibratedClassifierCV(base_svm, cv=3, method="sigmoid")
    calibrated_clf.fit(X_train, y_train)

    probs = calibrated_clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    return calibrated_clf, probs, preds, acc, fpr, tpr, roc_auc


if __name__ == "__main__":
    print("Preparing dataset splits...")
    train_df, test_df = prepare_splits()
    print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}")

    print("\n--- Training and evaluating LBP ---")
    X_tr_lbp, y_tr, _, _ = build_features(train_df, feature_type="lbp", crop_ratio=0.35)
    X_te_lbp, y_te, te_ids, te_crops = build_features(test_df, feature_type="lbp", crop_ratio=0.35)
    _, probs_lbp, preds_lbp, acc_lbp, fpr_lbp, tpr_lbp, auc_lbp = train_eval_svm(
        X_tr_lbp, y_tr, X_te_lbp, y_te
    )

    print("\n--- Training and evaluating HOG ---")
    X_tr_hog, _, _, _ = build_features(train_df, feature_type="hog", crop_ratio=0.35)
    X_te_hog, _, _, _ = build_features(test_df, feature_type="hog", crop_ratio=0.35)
    _, probs_hog, preds_hog, acc_hog, fpr_hog, tpr_hog, auc_hog = train_eval_svm(
        X_tr_hog, y_tr, X_te_hog, y_te
    )

    print("\n=== Results (Crop Ratio = 0.35) ===")
    print(f"LBP -> Accuracy: {acc_lbp:.4f} | AUC: {auc_lbp:.4f}")
    print(f"HOG -> Accuracy: {acc_hog:.4f} | AUC: {auc_hog:.4f}")

    # ROC Curve
    plt.figure(figsize=(7, 5))
    plt.plot(fpr_lbp, tpr_lbp, label=f"LBP (Acc={acc_lbp:.3f}, AUC={auc_lbp:.3f})")
    plt.plot(fpr_hog, tpr_hog, label=f"HOG (Acc={acc_hog:.3f}, AUC={auc_hog:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison: LBP vs HOG")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "roc_curve.png"), dpi=200)
    plt.close()

    # Crop Size Experiment
    print("\n--- Evaluating crop size effect ---")
    crop_ratios = [0.22, 0.35, 0.48]
    crop_accs = []
    for r in crop_ratios:
        X_tr_r, _, _, _ = build_features(train_df, feature_type="lbp", crop_ratio=r)
        X_te_r, _, _, _ = build_features(test_df, feature_type="lbp", crop_ratio=r)
        _, _, _, acc_r, _, _, _ = train_eval_svm(X_tr_r, y_tr, X_te_r, y_te)
        crop_accs.append(acc_r)
        print(f"Crop Ratio {r}: Accuracy = {acc_r:.4f}")

    plt.figure(figsize=(6, 4))
    plt.plot([str(r) for r in crop_ratios], crop_accs, marker="o")
    plt.xlabel("Crop Ratio")
    plt.ylabel("Accuracy")
    plt.title("Effect of Mouth Crop Size (LBP)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "crop_size_effect.png"), dpi=200)
    plt.close()

    # Save False Positives examples
    fp_dir = os.path.join(OUT_DIR, "false_positives")
    os.makedirs(fp_dir, exist_ok=True)
    fp_indices = [i for i in range(len(y_te)) if preds_lbp[i] == 1 and y_te[i] == 0]
    for idx in fp_indices[:10]:
        out_path = os.path.join(fp_dir, f"fp_{te_ids[idx]}_prob{probs_lbp[idx]:.2f}.jpg")
        cv2.imwrite(out_path, te_crops[idx])

    print(f"\nDone! Results saved to: {OUT_DIR}")