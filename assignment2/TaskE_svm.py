"""
Task E - TESS transit classification with a Support Vector Machine.

Everything except the model is the same as in the Random Forest / Decision Tree
notebook, so the results are directly comparable:
  - same data (1000 flux bins per light curve)
  - same split (test_size=0.2, stratify=y, random_state=42)
  - same balancing of the training set (350 light curves per class)
  - same decision threshold method (Youden's J from the ROC curve)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, precision_score, roc_auc_score, roc_curve

# ---------------- settings (same as Decision Tree / Random Forest) ----------------
CSV_PATH = "/Users/krishalishah/tess_data.csv"
REPORT_PATH = "report_svm_assignment2_taskE.txt"
N_BINS = 1000
SAMPLES_PER_CLASS = 350
RANDOM_STATE = 42

# ---------------- SVM settings (the only thing that differs) ----------------
KERNEL = "rbf"      # shape of the boundary: "rbf" (curved) or "linear" (straight)
C = 1.0             # how strictly to fit the training data
GAMMA = "scale"     # how local the rbf kernel is

np.random.seed(RANDOM_STATE)


# ---------------- 1. load data ----------------
df = pd.read_csv(CSV_PATH)
X = df[[f"flux_{i:04d}" for i in range(N_BINS)]].values
y = df["label"].values

# ---------------- 2. split (same as Decision Tree) ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

# ---------------- 3. balance training set (same as Decision Tree) ----------------
# Each class has more than 350 training curves, so this just picks 350 at random.
idx0 = np.random.choice(np.where(y_train == 0)[0], SAMPLES_PER_CLASS, replace=False)
idx1 = np.random.choice(np.where(y_train == 1)[0], SAMPLES_PER_CLASS, replace=False)
X_train = np.vstack([X_train[idx0], X_train[idx1]])
y_train = np.concatenate([np.zeros(SAMPLES_PER_CLASS), np.ones(SAMPLES_PER_CLASS)])
shuffle = np.random.permutation(len(y_train))
X_train, y_train = X_train[shuffle], y_train[shuffle]

# ---------------- 4. train SVM ----------------
# SVMs measure distances, so the features must be scaled first
# (the scaler is fitted on the training data only).
model = make_pipeline(StandardScaler(),
                      SVC(kernel=KERNEL, C=C, gamma=GAMMA, random_state=RANDOM_STATE))
model.fit(X_train, y_train)

# ---------------- 5. predict with Youden's J threshold (same as Decision Tree) ----------------
scores = model.decision_function(X_test)   # distance from the boundary
fpr, tpr, thresholds = roc_curve(y_test, scores)
threshold = thresholds[np.argmax(tpr - fpr)]
y_pred = (scores >= threshold).astype(int)

# ---------------- 6. results ----------------
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
precision = precision_score(y_test, y_pred)
auc = roc_auc_score(y_test, scores)

report = f"""Task E - Support Vector Machine (sklearn.svm.SVC)
Split: test_size=0.2, stratify=y, random_state={RANDOM_STATE}; training set balanced to {SAMPLES_PER_CLASS} per class
Hyperparameters: kernel={KERNEL}, C={C}, gamma={GAMMA}
Decision threshold (Youden J): {threshold:.4f}

Confusion matrix (rows = true, columns = predicted):
                  Pred Non-Planet  Pred Planet
  True Non-Planet  {tn:>14d}  {fp:>11d}
  True Planet      {fn:>14d}  {tp:>11d}

Precision: {precision:.4f}
AUC-ROC:   {auc:.4f}
"""
print(report)
with open(REPORT_PATH, "w") as f:
    f.write(report)
print(f"Saved report to {REPORT_PATH}")
