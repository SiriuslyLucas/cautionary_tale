import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier  # Import Decision Tree Classifier

# Import tensor flow and necessary classes, this import sequence can likely be further optimized
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import tensorflow.keras.backend as K

# Reproducibility
RANDOM_STATE = 42 # Default value, can be changed
np.random.seed(RANDOM_STATE)

"""Classifier interfaces reserved for the detection course exercises."""

target_dir = ''

class RFClassifier:
    """
    Random Forest Classifier class

    Class for training and/or evaluating a Random Forest model
    Evaluation data should contain TESS flux values, with properly indexed flux columns
    """
    def __init__(self, paramsdic={}):
        """
        Initializes rf classifier from given hyperparameters
        Parameters
        ----------
        paramsdic: dict
        """
        self.n_estimators = paramsdic.get("n_estimators", 500)
        self.max_depth = paramsdic.get("max_depth", None)
        self.min_samples_leaf = paramsdic.get("min_samples_leaf", 1)
        self.min_samples_split = paramsdic.get("min_samples_split", 2)
        self.max_features = paramsdic.get("max_features",'sqrt')
        self.bootstrap = paramsdic.get("bootstrap", True)
        self.class_weight = paramsdic.get("class_weight", None)
        self.random_state = paramsdic.get("random_state", RANDOM_STATE)
        self.n_jobs = paramsdic.get("n_jobs", -1)
        self.oob_score = paramsdic.get("oob_score", True)

        self.csv_path = paramsdic.get("csv_path")
        self.n_bins = paramsdic.get("n_bins", 1000)
        self.samples_per_class = paramsdic.get("samples_per_class", 350)
        self.make_plots = paramsdic.get("make_plots", False)
        self.save_path = paramsdic.get("save_path", "examples")

        self.data_path = paramsdic.get("data_path")
        self.model_path = paramsdic.get("model_path", "examples/cnn_model")

        self.rfmodel = False    # Default value, changed upon generating or loading model

    def create_balanced_dataset(self, X, y):
        """
        Creates a balanced dataset for training
        :return:
        """
        print("\n" + "=" * 70)
        print("CREATING BALANCED DATASET")
        print("=" * 70)

        X0 = X[y == 0]
        X1 = X[y == 1]
        print(f"Original - Class 0: {len(X0)}, Class 1: {len(X1)}")

        def augment_to_target(X_orig, n_target):
            if len(X_orig) >= n_target:
                idx = np.random.choice(len(X_orig), n_target, replace=False)
                return X_orig[idx]

            X_result = [X_orig]
            while len(np.vstack(X_result)) < n_target:
                n_needed = n_target - len(np.vstack(X_result))
                idx = np.random.choice(len(X_orig), min(len(X_orig), n_needed))
                aug_type = np.random.rand()
                if aug_type < 0.25:
                    X_aug = X_orig[idx] + np.random.normal(0, 0.01, (len(idx), X_orig.shape[1]))
                elif aug_type < 0.5:
                    scale = 1.0 + np.random.uniform(-0.03, 0.03, (len(idx), 1))
                    X_aug = X_orig[idx] * scale
                elif aug_type < 0.75:
                    shifts = np.random.randint(-20, 20, len(idx))
                    X_aug = np.array([np.roll(X_orig[i], s) for i, s in zip(idx, shifts)])
                else:
                    X_aug = X_orig[idx] * (1.0 + np.random.uniform(-0.02, 0.02, (len(idx), 1)))
                    X_aug += np.random.normal(0, 0.008, X_aug.shape)
                X_result.append(X_aug)
            X_final = np.vstack(X_result)
            return X_final[:n_target]

        X0_bal = augment_to_target(X0, self.samples_per_class)
        X1_bal = augment_to_target(X1, self.samples_per_class)
        print(f"Balanced - Class 0: {len(X0_bal)}, Class 1: {len(X1_bal)}")

        X_bal = np.vstack([X0_bal, X1_bal])
        y_bal = np.concatenate([np.zeros(self.samples_per_class), np.ones(self.samples_per_class)])

        idx = np.arange(len(X_bal))
        np.random.shuffle(idx)
        return X_bal[idx], y_bal[idx]

    def load_data(self, use_scaler=False):
        """
        Load TESS data from csv file for training and testing
        :param
        use_scaler: Boolean
        :returns
        Training and test data for fluxes, labels, test metadata, test flux errors, scaler
        """
        print("\n" + "=" * 70)
        print("LOADING DATA")
        print("=" * 70)

        df = pd.read_csv(self.csv_path)
        print(f"Dataset: {df.shape[0]} samples")

        flux_cols = [f'flux_{i:04d}' for i in range(self.n_bins)]
        flux_err_cols = [f'flux_err_{i:04d}' for i in range(self.n_bins)]
        X = df[flux_cols].values
        X_err = df[flux_err_cols].values
        y = df['label'].values

        metadata_cols = ['toi_name', 'tic', 'label', 'disp', 'period_d', 't0_bjd', 'dur_hr', 'sector']
        metadata = df[metadata_cols]

        print("Original distribution:")
        print(f"  Class 0: {(y == 0).sum()}, Class 1: {(y == 1).sum()}")
        if (y == 0).sum() > 0:
            print(f"  Ratio: {(y == 1).sum() / (y == 0).sum():.2f}:1")

        X_train, X_test, y_train, y_test, X_err_train, X_err_test, idx_train, idx_test = train_test_split(
            X, y, X_err, np.arange(len(y)),
            test_size=0.2,
            random_state=self.random_state,
            stratify=y
        )
        print(f"Initial split - Train: {len(X_train)}, Test: {len(X_test)}")

        # Balance training set
        X_train, y_train = self.create_balanced_dataset(X_train, y_train)

        scaler = None
        if use_scaler:
            print("\n" + "=" * 70)
            print("STANDARDIZATION")
            print("=" * 70)
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            print(f"Train: mean={X_train.mean():.6f}, std={X_train.std():.6f}")
            print(f"Test:  mean={X_test.mean():.6f}, std={X_test.std():.6f}")

        metadata_test = metadata.iloc[idx_test].reset_index(drop=True)
        print(f"Final - X_train: {X_train.shape}, X_test: {X_test.shape}")
        print(f"Train dist: 0={(y_train == 0).sum()}, 1={(y_train == 1).sum()}")

        # Return X_test copy (for optional inverse transform plotting if scaler is used)
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        self.metadata_test = metadata_test
        self.X_err_test = X_err_test
        self.scaler = scaler
        self.idx_train, self.idx_test = idx_train, idx_test
        self.X_test_orig = X_test.copy()
        return X_train, X_test, y_train, y_test, metadata_test, X_test.copy(), X_err_test, scaler

    def build_random_forest(self):
        """
        Build RF model, using input parameters
        Returns
        -------
        Untrained RF Model object
        """
        rf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            min_samples_split=self.min_samples_split,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            oob_score=self.oob_score
        )
        self.rfmodel = rf
        return rf

    def train_model(self):
        """
        Train the initialized RF model
        Returns
        --------
        RF Model object
        """
        self.rfmodel.fit(self.X_train, self.y_train)
        if hasattr(self.rfmodel, 'oob_score_') and self.rfmodel.oob_score_ is not None:
            print(f"OOB Score: {self.rfmodel.oob_score_:.4f}")
        return self.rfmodel

    def evaluate_with_optimal_threshold(self):
        """
        Evaluates the RF model and calculates best threshold for binary classification
        Returns
        -------
        Best predictions, corresponding probabilities, calculated best threshold
        """
        print("\n" + "=" * 70)
        print("THRESHOLD OPTIMIZATION & EVALUATION")
        print("=" * 70)

        proba = self.rfmodel.predict_proba(self.X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(self.y_test, proba)
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_thresh = thresholds[best_idx]

        y_pred_default = (proba >= 0.5).astype(int)
        y_pred_best = (proba >= best_thresh).astype(int)

        auc = roc_auc_score(self.y_test, proba)
        acc_default = accuracy_score(self.y_test, y_pred_default)
        acc_best = accuracy_score(self.y_test, y_pred_best)

        print(f"Optimal threshold: {best_thresh:.4f} (default=0.5)")
        print(f"  At this threshold: TPR={tpr[best_idx]:.4f}, FPR={fpr[best_idx]:.4f}")
        print(f"AUC-ROC: {auc:.4f}")
        print(f"Accuracy @0.5: {acc_default:.4f} ({acc_default * 100:.2f}%)")
        print(f"Accuracy @{best_thresh:.4f}: {acc_best:.4f} ({acc_best * 100:.2f}%)")

        print("\nClassification report (optimal threshold):")
        print(classification_report(self.y_test, y_pred_best, target_names=['Non-Planet', 'Planet'], digits=4,
                                    zero_division=0))

        self.best_thresh = best_thresh
        self.y_pred_best = y_pred_best
        self.proba = proba
        self.acc_best = acc_best
        return y_pred_best, proba, best_thresh, (fpr, tpr, thresholds)

    def plot_confusion_matrix_image(self, foldername='rf_model'):
        """
        Plots confusion matrix of RF model, after evaluation
        Parameters
        ----------
        foldername: str
        """
        cm = confusion_matrix(self.y_test, self.y_pred_best)
        fig = plt.figure(figsize=(6, 5))
        ax = plt.gca()
        im = ax.imshow(cm, interpolation='nearest')
        ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(2),
               yticks=np.arange(2),
               xticklabels=['Non-Planet', 'Planet'],
               yticklabels=['Non-Planet', 'Planet'],
               xlabel='Predicted', ylabel='True',
               title=f'Confusion Matrix (threshold={self.best_thresh:.3f})')
        total = cm.sum()
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                count = cm[i, j]
                pct = (count / total * 100) if total > 0 else 0.0
                ax.text(j, i, f"{count}\n({pct:.1f}%)", ha='center', va='center')
        plt.tight_layout()
        imgpath = self.save_path+'/'+foldername+'/confusion_matrix_rf.png'
        plt.savefig(imgpath, dpi=300)
        print(f"Saved: {imgpath}")
        plt.close(fig)

    def plot_roc_curve(self, foldername='rf_model'):
        fpr, tpr, _ = roc_curve(self.y_test, self.proba)
        auc = roc_auc_score(self.y_test, self.proba)
        fig = plt.figure(figsize=(6, 5))
        ax = plt.gca()
        ax.plot(fpr, tpr, linewidth=2)
        ax.plot([0, 1], [0, 1], linestyle='--')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve (AUC={auc:.4f})')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        imgpath = self.save_path + '/' + foldername + '/roc_curve_rf.png'
        plt.savefig(imgpath, dpi=300)
        print(f"Saved: {imgpath}")
        plt.close(fig)

    def plot_pr_curve(self, foldername='rf_model'):
        precision, recall, _ = precision_recall_curve(self.y_test, self.proba)
        ap = average_precision_score(self.y_test, self.proba)
        fig = plt.figure(figsize=(6, 5))
        ax = plt.gca()
        ax.plot(recall, precision, linewidth=2)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'Precision-Recall Curve (AP={ap:.4f})')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        imgpath = self.save_path + '/' + foldername + '/pr_curve_rf.png'
        plt.savefig(imgpath, dpi=300)
        print(f"Saved: {imgpath}")
        plt.close(fig)

    def plot_probability_histograms(self, foldername='rf_model'):
        fig = plt.figure(figsize=(6, 5))
        ax = plt.gca()
        ax.hist(self.proba[self.y_test == 0], bins=30, alpha=0.6, label='Non-Planet', density=True)
        ax.hist(self.proba[self.y_test == 1], bins=30, alpha=0.6, label='Planet', density=True)
        ax.set_xlabel('Predicted Probability (class=1)')
        ax.set_ylabel('Density')
        ax.set_title('Predicted Probability Distributions by Class')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        imgpath = self.save_path + '/' + foldername + '/probability_hist_rf.png'
        plt.savefig(imgpath, dpi=300)
        print(f"Saved: {imgpath}")
        plt.close(fig)

    def plot_lightcurve_sample(self, idx, save_prefix='sample_lightcurve_RF', foldername='rf_model'):
        # Make a single-figure plot for one sample (no subplots)
        x_std = self.X_test_orig[idx].reshape(1, -1)
        if self.scaler is not None:
            x_orig = self.scaler.inverse_transform(x_std).flatten()
            yerr = self.X_err_test[idx]
        else:
            x_orig = x_std.flatten()
            yerr = self.X_err_test[idx]

        fig = plt.figure(figsize=(10, 4))
        ax = plt.gca()
        ax.errorbar(np.arange(len(x_orig)), x_orig, yerr=yerr, fmt='o', markersize=2, alpha=0.6)
        ax.axhline(np.median(x_orig), linestyle='--', linewidth=1)
        ax.set_xlabel('Time Bin')
        ax.set_ylabel('Flux')

        toi = self.metadata_test.loc[idx, 'toi_name']
        tic = self.metadata_test.loc[idx, 'tic']
        disp = self.metadata_test.loc[idx, 'disp']
        sector = self.metadata_test.loc[idx, 'sector']

        tstr = f'TOI {toi} (TIC {tic}, {disp}) - Sector {sector}'
        if self.proba is not None and self.y_test is not None and self.y_pred_best is not None:
            pred_str = 'Transit' if self.y_pred_best[idx] == 1 else 'Non-Transit'
            true_str = 'Transit' if self.y_test[idx] == 1 else 'Non-Transit'
            tstr += f'\nTrue: {true_str} | Pred: {pred_str} (p={self.proba[idx]:.3f})'

        ax.set_title(tstr)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        path = f"{save_prefix}_{idx}.png"
        path = self.save_path + '/' + foldername + '/' + path
        plt.savefig(path, dpi=300)
        print(f"Saved: {path}")
        plt.close(fig)

    def make_statistic_plots(self, foldername='rf_model'):
        """
        Outputs four statistic plots to desired folder
        Parameters
        ----------
        foldername: str
        """
        if not os.path.exists(self.save_path + '/' + foldername + '/'):
            os.makedirs(self.save_path + '/' + foldername + '/')
        self.plot_confusion_matrix_image(foldername)
        self.plot_roc_curve(foldername)
        self.plot_pr_curve(foldername)
        self.plot_probability_histograms(foldername)

        num_samples = min(4, len(self.X_test_orig))
        idxs = np.random.choice(len(self.X_test_orig), num_samples, replace=False)
        for i in idxs:
            self.plot_lightcurve_sample(i, save_prefix='sample_lightcurve_RF', foldername=foldername)

    def save_model(self, foldername='rf_model'):
        """
        Saves trained model to a desired folder
        Parameters
        ----------
        foldername: str
        """
        if not os.path.exists(self.save_path + '/' + foldername + '/'):
            os.makedirs(self.save_path + '/' + foldername + '/')
        modelpath = self.save_path + '/' + foldername
        joblib.dump(self.rfmodel, modelpath + '/tess_rf_model.joblib')
        np.save(modelpath + '/rf_optimal_threshold.npy', self.best_thresh)
        print("Saved: {0:s}/tess_rf_model.joblib, {1:s}/rf_optimal_threshold.npy".format(
            modelpath, modelpath))

    def load_trained_model(self):
        """
        Loads a trained model, saving it under self.model
        Returns
        -------
        Trained RF Model (as object) and optimal or default probability threshold
        """
        model = joblib.load(self.model_path + '/tess_rf_model.joblib')
        try:
            thresh = np.load(self.model_path + '/rf_optimal_threshold.npy')
        except:
            thresh = 0.5 # Just use 0.5 if no optimal threshold file

        self.rfmodel = model
        self.best_thresh = thresh
        return self.rfmodel, self.best_thresh

    def load_eval_data(self):
        """
        Loads TESS data in CSV format to be evaluated by a trained RF model
        Returns
        -------
        Fluxes and corresponding labels (as 1D arrays)
        """
        df = pd.read_csv(self.data_path)
        flux_cols = [c for c in df.columns if c.startswith('flux_') and not c.startswith('flux_err')]
        fluxes = df[flux_cols].values
        label = df['label'].values
        self.fluxes = fluxes
        self.label = label
        return self.fluxes, self.label

    def predict_transit(self):
        """
        Given loaded evaluation data, predicts whether each row records a transit
        Returns
        -------
        Output predictions for each data row, with corresponding probabilities
        """
        probs = self.rfmodel.predict_proba(self.fluxes)
        outputProbs = np.zeros(np.shape(probs)[0])
        self.prediction = (probs[:,1] >= self.best_thresh)
        for i in range(np.shape(probs)[0]):
            if self.prediction[i] == True:
                outputProbs[i] = probs[i,1]
            else:
                outputProbs[i] = probs[i,0]
        self.probability = outputProbs
        return self.prediction, self.probability

    def evaluate_model(self):
        """
        Evaluates/tests trained model against evaluation data
        """
        if self.rfmodel == False:
            try:
                print("No model initialized, attempting to load a pretrained model")
                self.load_trained_model()
            except:
                print("No initialized or pretrained model found, please add or generate one")
        try:
            self.load_eval_data()
            preds, probs = self.predict_transit()
            print('Prediction: ' + str(preds))
            print('Probability: ' + str(probs))
            print('Best Threshold: ' + str(self.best_thresh))
        except:
            print("No data found")

    def run(self):
        """
        Run full pipeline for RF model building and training
        Returns
        --------
        Best threshold
        """
        self.load_data()
        self.build_random_forest()
        self.train_model()
        self.evaluate_with_optimal_threshold()
        return self.best_thresh


class CNNClassifier:
    """
    CNN Classifier class

    This class is used to train and evaluate/predict with a CNN model, following input parameters
    For evaluating/predicting, the evaluate_model() method can be used on TESS data with labeled and indexed
    flux columns
    """
    def __init__(self, paramsdic={}):
        """
        Initialize Convolutional Neural Net object
        Parameters
        ----------
        paramsdic: dict
        """

        self.random_state = paramsdic.get("random_state", RANDOM_STATE)
        self.epochs = paramsdic.get("epochs", 100)
        self.convolve = paramsdic.get("convolve", True)
        self.classification_layers = paramsdic.get("classification_layers", [512, 256, 128])

        self.csv_path = paramsdic.get("csv_path")
        self.n_bins = paramsdic.get("n_bins", 1000)
        self.samples_per_class = paramsdic.get("samples_per_class", 350)
        self.make_plots = paramsdic.get("make_plots", False)
        self.save_path = paramsdic.get("save_path", "examples")

        self.data_path = paramsdic.get("data_path")
        self.model_path = paramsdic.get("model_path", "examples/default_cnn")

        self.CNNModel = False

    def focal_loss(self, gamma=2.5, alpha=0.75):
        """
        Custom focal loss optimized for severe imbalance (binary).
        """

        def focal_loss_fixed(y_true, y_pred):
            epsilon = K.epsilon()
            y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)

            pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
            alpha_factor = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
            focal_weight = alpha_factor * K.pow(1 - pt, gamma)
            bce = -K.log(pt)
            return K.mean(focal_weight * bce)

        return focal_loss_fixed

    def create_balanced_dataset(self, X, y):
        """Create a perfectly balanced dataset via lightweight augmentations."""
        print("\n" + "=" * 70)
        print("CREATING BALANCED DATASET")
        print("=" * 70)

        X_class0 = X[y == 0]
        X_class1 = X[y == 1]

        print(f"Original - Class 0: {len(X_class0)}, Class 1: {len(X_class1)}")

        def augment_to_target(X_orig, n_target):
            if len(X_orig) >= n_target:
                idx = np.random.choice(len(X_orig), n_target, replace=False)
                return X_orig[idx]

            X_result = [X_orig]
            while len(np.vstack(X_result)) < n_target:
                # number we still need (cap to avoid oversampling too big chunks)
                n_needed = n_target - len(np.vstack(X_result))
                idx = np.random.choice(len(X_orig), min(len(X_orig), n_needed))

                aug_type = np.random.rand()
                if aug_type < 0.25:
                    # Additive Gaussian noise
                    X_aug = X_orig[idx] + np.random.normal(0, 0.01, (len(idx), X_orig.shape[1]))
                elif aug_type < 0.5:
                    # Multiplicative scaling
                    scale = 1.0 + np.random.uniform(-0.03, 0.03, (len(idx), 1))
                    X_aug = X_orig[idx] * scale
                elif aug_type < 0.75:
                    # Circular shift (time shift)
                    shifts = np.random.randint(-20, 20, len(idx))
                    X_aug = np.array([np.roll(X_orig[i], s) for i, s in zip(idx, shifts)])
                else:
                    # Mild combo: small scale + small noise
                    X_aug = X_orig[idx] * (1.0 + np.random.uniform(-0.02, 0.02, (len(idx), 1)))
                    X_aug += np.random.normal(0, 0.008, X_aug.shape)

                X_result.append(X_aug)

            X_final = np.vstack(X_result)
            return X_final[:n_target]

        X0_bal = augment_to_target(X_class0, self.samples_per_class)
        X1_bal = augment_to_target(X_class1, self.samples_per_class)

        print(f"Balanced - Class 0: {len(X0_bal)}, Class 1: {len(X1_bal)}")

        X_balanced = np.vstack([X0_bal, X1_bal])
        y_balanced = np.concatenate([np.zeros(self.samples_per_class), np.ones(self.samples_per_class)])

        # Shuffle
        idx = np.arange(len(X_balanced))
        np.random.shuffle(idx)

        return X_balanced[idx], y_balanced[idx]

    def load_data(self):
        """Load CSV, split, balance train set, and standardize features."""
        print("\n" + "=" * 70)
        print("LOADING DATA")
        print("=" * 70)

        df = pd.read_csv(self.csv_path)
        print(f"Dataset: {df.shape[0]} samples")

        flux_cols = [f'flux_{i:04d}' for i in range(self.n_bins)]
        flux_err_cols = [f'flux_err_{i:04d}' for i in range(self.n_bins)]
        X = df[flux_cols].values
        X_err = df[flux_err_cols].values
        y = df['label'].values

        metadata_cols = ['toi_name', 'tic', 'label', 'disp', 'period_d', 't0_bjd', 'dur_hr', 'sector']
        metadata = df[metadata_cols]

        print("\nOriginal distribution:")
        print(f"  Class 0: {(y == 0).sum()}, Class 1: {(y == 1).sum()}")
        if (y == 0).sum() > 0:
            print(f"  Ratio: {(y == 1).sum() / (y == 0).sum():.2f}:1")

        # Train/test split (keep errors aligned; stratify to preserve class ratio)
        X_train, X_test, y_train, y_test, X_err_train, X_err_test, idx_train, idx_test = train_test_split(
            X, y, X_err, np.arange(len(y)),
            test_size=0.2,
            random_state=self.random_state,
            stratify=y
        )

        print(f"\nInitial split - Train: {len(X_train)}, Test: {len(X_test)}")

        # Balance training set
        X_train, y_train = self.create_balanced_dataset(X_train, y_train)

        # Standardize (fit on train, apply to test)
        print("\n" + "=" * 70)
        print("STANDARDIZATION")
        print("=" * 70)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        print(f"Train: mean={X_train.mean():.6f}, std={X_train.std():.6f}")
        print(f"Test:  mean={X_test.mean():.6f}, std={X_test.std():.6f}")

        # Reshape for Conv1D: (samples, timesteps, channels)
        X_train = X_train.reshape(-1, self.n_bins, 1)
        X_test = X_test.reshape(-1, self.n_bins, 1)

        metadata_test = metadata.iloc[idx_test].reset_index(drop=True)

        print(f"\nFinal - X_train: {X_train.shape}, X_test: {X_test.shape}")
        print(f"Train dist: 0={(y_train == 0).sum()}, 1={(y_train == 1).sum()}")

        # Return standardized test for model input, but also return the standardized
        # copy (X_test_orig) so we can inverse-transform for plotting with error bars.
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        self.metadata_test = metadata_test
        self.X_err_test = X_err_test
        self.scaler = scaler
        self.X_test_orig = X_test.copy()
        self.X_err_test = X_err_test
        return X_train, X_test, y_train, y_test, metadata_test, X_test.copy(), X_err_test, scaler

    def build_simple_cnn(self, convolve=False):
        """Simpler CNN to prevent overfitting on small datasets."""
        print("\n" + "=" * 70)
        print("BUILDING SIMPLIFIED CNN")
        print("=" * 70)

        # Start the model, with input shape depending on whether or not user choses to include convolution
        if convolve:
            model = models.Sequential([
                layers.Input(shape=(self.n_bins, 1))
            ])

        else:
            model = models.Sequential([
                layers.Input(shape=(self.n_bins,))
            ])

        # If user includes convolution layer
        if convolve:
            featureExtraction = [
                # Feature extraction
                layers.Conv1D(64, kernel_size=3, padding='same', activation='relu'),
                layers.BatchNormalization(),
                layers.MaxPooling1D(2),
                layers.Dropout(0.3),

                layers.Conv1D(128, kernel_size=3, padding='same', activation='relu'),
                layers.BatchNormalization(),
                layers.MaxPooling1D(2),
                layers.Dropout(0.3),

                layers.Conv1D(256, kernel_size=3, padding='same', activation='relu'),
                layers.BatchNormalization(),
                layers.GlobalAveragePooling1D(),
                layers.Dropout(0.4)
            ]
            for x in featureExtraction:
                model.add(x)

        # Build hidden classification layers from parameters
        for val in self.classification_layers:
            x = layers.Dense(int(val), activation='relu', kernel_regularizer=regularizers.l2(0.001))
            y = layers.Dropout(0.2)
            model.add(x)
            model.add(y)

        # Add final classification layer
        model.add(layers.Dense(1, activation='sigmoid'))

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0005),
            loss=self.focal_loss(gamma=2.5, alpha=0.75),
            metrics=['accuracy',
                     keras.metrics.Precision(name='precision'),
                     keras.metrics.Recall(name='recall'),
                     keras.metrics.AUC(name='auc')]
        )

        model.summary()
        print("\nUsing Focal Loss (gamma=2.5, alpha=0.75)")
        self.cnnmodel = model
        return model

    def train_model(self):
        """Train the model with AUC-centric callbacks."""
        print("\n" + "=" * 70)
        print("TRAINING")
        print("=" * 70)

        callbacks = [
            EarlyStopping(
                monitor='val_auc',
                patience=20,
                restore_best_weights=True,
                mode='max',
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_auc',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                mode='max',
                verbose=1
            ),
            ModelCheckpoint(
                'best_model_final.keras',
                monitor='val_auc',
                save_best_only=True,
                mode='max',
                verbose=1
            )
        ]

        history = self.cnnmodel.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_test, self.y_test),
            epochs=self.epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )

        self.history = history
        return history

    def evaluate_with_optimal_threshold(self):
        """Find an optimal threshold from ROC (Youden's J) and evaluate."""
        print("\n" + "=" * 70)
        print("THRESHOLD OPTIMIZATION & EVALUATION")
        print("=" * 70)

        y_pred_proba = self.cnnmodel.predict(self.X_test, verbose=0).flatten()
        fpr, tpr, thresholds = roc_curve(self.y_test, y_pred_proba)

        # Youden's J statistic
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_threshold = thresholds[optimal_idx]

        print(f"\nOptimal threshold: {optimal_threshold:.4f} (default=0.5)")
        print(f"  At this threshold: TPR={tpr[optimal_idx]:.4f}, FPR={fpr[optimal_idx]:.4f}")

        # Predictions with optimal vs default thresholds
        y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
        y_pred_default = (y_pred_proba >= 0.5).astype(int)

        # Metrics
        acc_optimal = accuracy_score(self.y_test, y_pred_optimal)
        acc_default = accuracy_score(self.y_test, y_pred_default)
        auc = roc_auc_score(self.y_test, y_pred_proba)

        print("\nResults:")
        print(f"  AUC-ROC: {auc:.4f}")
        print(f"  Accuracy (default threshold=0.5): {acc_default:.4f} ({acc_default * 100:.2f}%)")
        print(f"  Accuracy (optimal threshold={optimal_threshold:.4f}): {acc_optimal:.4f} ({acc_optimal * 100:.2f}%)")

        print("\nWith optimal threshold:")
        print(classification_report(self.y_test, y_pred_optimal,
                                    target_names=['Non-Planet', 'Planet'],
                                    digits=4,
                                    zero_division=0))

        print("\nPrediction distribution (optimal threshold):")
        print(f"  Predicted 0: {(y_pred_optimal == 0).sum()}")
        print(f"  Predicted 1: {(y_pred_optimal == 1).sum()}")
        print("True distribution:")
        print(f"  True 0: {(self.y_test == 0).sum()}")
        print(f"  True 1: {(self.y_test == 1).sum()}")

        self.best_thresh = optimal_threshold
        self.y_pred = y_pred_optimal
        self.y_pred_proba = y_pred_proba
        return y_pred_optimal, y_pred_proba, optimal_threshold

    def plot_lightcurves_with_predictions(self, foldername='cnn_model', n_samples=6):
        """Plot light curves with error bars and prediction info; save to file."""
        print("\n" + "=" * 70)
        print(f"PLOTTING LIGHTCURVES WITH PREDICTIONS (n={n_samples})")
        print("=" * 70)

        n_samples = min(n_samples, len(self.X_test_orig))

        # Select diverse samples: correct/incorrect for both classes
        correct_planet = np.where((self.y_test == 1) & (self.y_pred == 1))[0]
        incorrect_planet = np.where((self.y_test == 1) & (self.y_pred == 0))[0]
        correct_nonplanet = np.where((self.y_test == 0) & (self.y_pred == 0))[0]
        incorrect_nonplanet = np.where((self.y_test == 0) & (self.y_pred == 1))[0]

        selected_idx = []
        per_category = max(1, n_samples // 4)

        for idx_list in [correct_planet, incorrect_planet, correct_nonplanet, incorrect_nonplanet]:
            if len(idx_list) > 0:
                n_select = min(per_category, len(idx_list))
                selected_idx.extend(np.random.choice(idx_list, n_select, replace=False))

        while len(selected_idx) < n_samples:
            remaining = list(set(range(len(self.y_test))) - set(selected_idx))
            if remaining:
                selected_idx.append(np.random.choice(remaining))
            else:
                break

        selected_idx = np.array(selected_idx[:n_samples])

        # Figure layout
        n_cols = 2
        n_rows = (n_samples + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
        if n_samples == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for plot_i, idx in enumerate(selected_idx):
            ax = axes[plot_i]

            # Inverse transform to original scale for plotting
            flux_norm = self.X_test_orig[idx].flatten()
            flux_err = self.X_err_test[idx]
            flux_original = self.scaler.inverse_transform(flux_norm.reshape(1, -1)).flatten()

            time_bins = np.arange(len(flux_original))

            # Metadata
            toi_name = self.metadata_test.loc[idx, 'toi_name']
            tic = self.metadata_test.loc[idx, 'tic']
            disp = self.metadata_test.loc[idx, 'disp']
            sector = self.metadata_test.loc[idx, 'sector']

            true_label = self.y_test[idx]
            pred_label = self.y_pred[idx]
            pred_prob = self.y_pred_proba[idx]

            is_correct = (true_label == pred_label)
            true_str = 'Transit' if true_label == 1 else 'Non-Transit'
            pred_str = 'Transit' if pred_label == 1 else 'Non-Transit'

            # Errorbar plot
            ax.errorbar(time_bins, flux_original, yerr=flux_err, fmt='o', markersize=2,
                        ecolor='gray', elinewidth=0.5, capsize=0, alpha=0.6, label='Data')

            # Baseline median
            baseline = np.median(flux_original)
            ax.axhline(baseline, linestyle='--', linewidth=1, alpha=0.7, label='Baseline')

            ax.set_xlabel('Time Bin', fontsize=10, fontweight='bold')
            ax.set_ylabel('Flux (original scale)', fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right', fontsize=8)

            status_symbol = '✓' if is_correct else '✗'
            color = 'green' if is_correct else 'red'
            title = (f'TOI {toi_name} (TIC {tic}, {disp}) - TESS Sector {sector}\n'
                     f'True: {true_str} | Pred: {pred_str} (p={pred_prob:.3f}) {status_symbol}')
            ax.set_title(title, fontsize=10, fontweight='bold', color=color, pad=10)

            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2.0)

        # Hide unused axes
        for j in range(n_samples, len(axes)):
            axes[j].axis('off')

        plt.suptitle(f'Sample Light-curve Predictions (Threshold={self.best_thresh:.3f})',
                     fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        save_path = self.save_path + '/' + foldername
        plt.savefig(save_path + '/cnn_light_curve_predictions.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()

    def plot_all(self, foldername='cnn_model'):
        """Create and save confusion matrix and training curves. Optionally plot light curves."""
        print("\n" + "=" * 70)
        print("VISUALIZATIONS")
        print("=" * 70)

        if not os.path.exists(self.save_path + '/' + foldername + '/'):
            os.makedirs(self.save_path + '/' + foldername + '/')

        # Confusion matrix (Matplotlib-only)
        cm = confusion_matrix(self.y_test, self.y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(2),
               yticks=np.arange(2),
               xticklabels=['Non-Planet', 'Planet'],
               yticklabels=['Non-Planet', 'Planet'],
               xlabel='Predicted', ylabel='True',
               title=f'Confusion Matrix (threshold={self.best_thresh:.3f})')

        # Add counts and percentages
        total = cm.sum()
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                count = cm[i, j]
                pct = (count / total * 100) if total > 0 else 0.0
                ax.text(j, i, f"{count}\n({pct:.1f}%)", ha='center', va='center', color='black', fontsize=10)

        plt.tight_layout()
        imgpath = self.save_path + '/' + foldername
        plt.savefig(imgpath + '/confusion_matrix_cnn.png', dpi=300)
        print("Saved: confusion_matrix_cnn.png")
        plt.close()

        # Training history
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        metrics = [('loss', 'Loss'), ('accuracy', 'Accuracy'),
                   ('auc', 'AUC'), ('recall', 'Recall')]

        for idx, (metric, title) in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            if metric in self.history.history and f'val_{metric}' in self.history.history:
                ax.plot(self.history.history[metric], label='Train', linewidth=2)
                ax.plot(self.history.history[f'val_{metric}'], label='Val', linewidth=2)
                ax.set_xlabel('Epoch')
                ax.set_ylabel(title)
                ax.set_title(f'{title} vs Epoch', fontweight='bold')
                ax.legend()
                ax.grid(alpha=0.3)

        plt.suptitle('Training History - Final Model', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(imgpath + '/training_history_cnn.png', dpi=300)
        print("Saved: training_history_cnn.png")
        plt.close()

        # Optional: light-curve panel
        if self.X_test_orig is not None and self.X_err_test is not None and self.scaler is not None:
            self.plot_lightcurves_with_predictions(foldername = foldername, n_samples=6)

    def save_model(self, foldername='cnn_model'):
        """
        Saves trained model to a desired folder
        Parameters
        ----------
        foldername: str
        """
        if not os.path.exists(self.save_path + '/' + foldername + '/'):
            os.makedirs(self.save_path + '/' + foldername + '/')
        modelpath = self.save_path + '/' + foldername
        self.cnnmodel.save(modelpath + '/tess_cnn_model.keras')
        np.save(modelpath + '/cnn_optimal_threshold.npy', self.best_thresh)
        joblib.dump(self.scaler, modelpath + '/cnn_scaler.joblib')
        print("Saved: {0:s}/tess_cnn_model.joblib, {1:s}/cnn_optimal_threshold.npy".format(
            modelpath, modelpath))
        print("Saved: {0:s}/cnn_scaler.joblib".format(modelpath))

    def load_trained_model(self):
        """
        Loads a trained model, saving it under self.model
        Returns
        -------
        Trained CNN Model (as object) and optimal or default probability threshold
        """
        # Load model with compile=False, useful only for inference
        model = models.load_model(self.model_path + '/tess_cnn_model.keras', compile=False)
        try:
            thresh = np.load(self.model_path + '/cnn_optimal_threshold.npy')
        except:
            thresh = 0.5 # Just use 0.5 if no optimal threshold file

        self.cnnmodel = model
        self.best_thresh = thresh
        # Attempt to load a saved scaler from the model directory, to apply to test data
        try:
            self.scaler = joblib.load(self.model_path + '/cnn_scaler.joblib')
        except:
            self.scaler = None
        return self.cnnmodel, self.best_thresh, self.scaler

    def load_eval_data(self):
        """
        Loads TESS data in CSV format to be evaluated by a trained CNN model
        Returns
        -------
        Loaded fluxes with corresponding labels (1=transit, 0=no transit)
        """
        df = pd.read_csv(self.data_path)
        flux_cols = [c for c in df.columns if c.startswith('flux_') and not c.startswith('flux_err')]
        fluxes = df[flux_cols].values
        # Scale fluxes using loaded scaler, if available
        # Since we trained on scaled data, we should apply our scaler to evaluation data
        if self.scaler != None:
            fluxes = self.scaler.transform(fluxes)
        else:
            print("No scaler found, evaluating raw input data...")
        # Reshaping the fluxes seems to prevent "unknown rank" errors when predicting
        fluxes = fluxes.reshape(np.shape(fluxes)[0], np.shape(fluxes)[1], 1)
        label = df['label'].values
        self.fluxes = fluxes
        self.label = label
        return self.fluxes, self.label

    def predict_transit(self):
        """
        Given loaded evaluation data, predicts whether each row records a transit
        Returns
        -------
        Output predictions for each data row, with corresponding probabilities
        """
        probs = (self.cnnmodel.predict(self.fluxes)).flatten()
        self.prediction = (probs >= self.best_thresh)
        self.probability = probs
        return self.prediction, self.probability

    def run(self):
        """
        Runs the model building pipeline and saves the trained model in self.cnnmodel, while returning
        the optimal threshold (partly for debugging purposes)
        Returns
        -------
        Optimally calculated threshold for evaluating predictions
        """
        self.load_data()
        self.build_simple_cnn(convolve=self.convolve)
        self.train_model()
        self.evaluate_with_optimal_threshold()
        return self.best_thresh

    def evaluate_model(self):
        """
        Runs the test/evaluation pipeline to estimate if given flux data contains a transit
        """
        if self.cnnmodel == False:
            try:
                print("No model initialized, attempting to load a pretrained model")
                self.load_trained_model()
            except:
                print("No initialized or pretrained model found, please add or generate one")
        # Load evaluation data and output predictions, probabilities, and best threshold
        self.load_eval_data()
        preds, probs = self.predict_transit()
        print('Predictions: ' + str(preds))
        print('Probabilities: ' + str(probs))
        print('Optimal Threshold: ' + str(self.best_thresh))


class DTClassifier:
    """
    Decision Tree classifier class

    This class is used to train and predict with a Decision Tree model, trainable with custom parameters from a
    YAML file
    Evaluation flux data should be in TESS format with labeled flux columns
    This class is very similar to the Random Forest class, with similar methods and outputs
    """
    def __init__(self, paramsdic={}):
        """
        Initialize DT object with desired parameters
        """
        self.max_depth = paramsdic.get("max_depth", 4)
        self.min_samples_split = paramsdic.get("min_samples_split", 5)
        self.min_samples_leaf = paramsdic.get("min_samples_leaf", 10)
        self.max_leaf_nodes = paramsdic.get("max_leaf_nodes", None)
        self.max_features = paramsdic.get("max_features", None)
        self.ccp_alpha = paramsdic.get("ccp_alpha", 0.01)
        self.oob_score = paramsdic.get("oob_score", True)

        self.csv_path = paramsdic.get("csv_path")
        self.random_state = paramsdic.get("random_state", 42)
        self.n_bins = paramsdic.get("n_bins", 1000)
        self.samples_per_class = paramsdic.get("samples_per_class", 350)
        self.make_plots = paramsdic.get("make_plots", False)
        self.save_path = paramsdic.get("save_path", "examples")

        self.data_path = paramsdic.get("data_path")
        self.model_path = paramsdic.get("model_path", "examples/dt_model")

        self.dtmodel = False

    def create_balanced_dataset(self, X, y):
        print("\n" + "=" * 70)
        print("CREATING BALANCED DATASET")
        print("=" * 70)

        X0 = X[y == 0]
        X1 = X[y == 1]
        print(f"Original - Class 0: {len(X0)}, Class 1: {len(X1)}")

        def augment_to_target(X_orig, n_target):
            if len(X_orig) >= n_target:
                idx = np.random.choice(len(X_orig), n_target, replace=False)
                return X_orig[idx]

            X_result = [X_orig]
            while len(np.vstack(X_result)) < n_target:
                n_needed = n_target - len(np.vstack(X_result))
                idx = np.random.choice(len(X_orig), min(len(X_orig), n_needed))
                aug_type = np.random.rand()
                if aug_type < 0.25:
                    X_aug = X_orig[idx] + np.random.normal(0, 0.01, (len(idx), X_orig.shape[1]))
                elif aug_type < 0.5:
                    scale = 1.0 + np.random.uniform(-0.03, 0.03, (len(idx), 1))
                    X_aug = X_orig[idx] * scale
                elif aug_type < 0.75:
                    shifts = np.random.randint(-20, 20, len(idx))
                    X_aug = np.array([np.roll(X_orig[i], s) for i, s in zip(idx, shifts)])
                else:
                    X_aug = X_orig[idx] * (1.0 + np.random.uniform(-0.02, 0.02, (len(idx), 1)))
                    X_aug += np.random.normal(0, 0.008, X_aug.shape)
                X_result.append(X_aug)
            X_final = np.vstack(X_result)
            return X_final[:n_target]

        X0_bal = augment_to_target(X0, self.samples_per_class)
        X1_bal = augment_to_target(X1, self.samples_per_class)
        print(f"Balanced - Class 0: {len(X0_bal)}, Class 1: {len(X1_bal)}")

        X_bal = np.vstack([X0_bal, X1_bal])
        y_bal = np.concatenate([np.zeros(self.samples_per_class), np.ones(self.samples_per_class)])

        idx = np.arange(len(X_bal))
        np.random.shuffle(idx)
        return X_bal[idx], y_bal[idx]

    def load_data(self, use_scaler=False):
        print("\n" + "=" * 70)
        print("LOADING DATA")
        print("=" * 70)

        df = pd.read_csv(self.csv_path)
        print(f"Dataset: {df.shape[0]} samples")

        flux_cols = [f'flux_{i:04d}' for i in range(self.n_bins)]
        flux_err_cols = [f'flux_err_{i:04d}' for i in range(self.n_bins)]
        X = df[flux_cols].values
        X_err = df[flux_err_cols].values
        y = df['label'].values

        metadata_cols = ['toi_name', 'tic', 'label', 'disp', 'period_d', 't0_bjd', 'dur_hr', 'sector']
        metadata = df[metadata_cols]

        print("Original distribution:")
        print(f"  Class 0: {(y == 0).sum()}, Class 1: {(y == 1).sum()}")
        if (y == 0).sum() > 0:
            print(f"  Ratio: {(y == 1).sum() / (y == 0).sum():.2f}:1")

        X_train, X_test, y_train, y_test, X_err_train, X_err_test, idx_train, idx_test = train_test_split(
            X, y, X_err, np.arange(len(y)),
            test_size=0.2,
            random_state=self.random_state,
            stratify=y
        )
        print(f"Initial split - Train: {len(X_train)}, Test: {len(X_test)}")

        # Balance training set
        X_train, y_train = self.create_balanced_dataset(X_train, y_train)

        scaler = None
        if use_scaler:
            print("\n" + "=" * 70)
            print("STANDARDIZATION")
            print("=" * 70)
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            print(f"Train: mean={X_train.mean():.6f}, std={X_train.std():.6f}")
            print(f"Test:  mean={X_test.mean():.6f}, std={X_test.std():.6f}")

        metadata_test = metadata.iloc[idx_test].reset_index(drop=True)
        print(f"Final - X_train: {X_train.shape}, X_test: {X_test.shape}")
        print(f"Train dist: 0={(y_train == 0).sum()}, 1={(y_train == 1).sum()}")

        # Return X_test copy (for optional inverse transform plotting if scaler is used)
        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test
        self.metadata_test = metadata_test
        self.X_test_orig = X_test.copy()
        self.X_err_test = X_err_test
        self.scaler = scaler
        return X_train, X_test, y_train, y_test, metadata_test, X_test.copy(), X_err_test, scaler

    def build_decision_tree(self):
        dtc = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_leaf_nodes=self.max_leaf_nodes,
            ccp_alpha=self.ccp_alpha
        )
        self.dtmodel = dtc
        return dtc

    def train_model(self):
        self.dtmodel.fit(self.X_train, self.y_train)
        if hasattr(self.dtmodel, 'oob_score_') and self.dtmodel.oob_score_ is not None:
            print(f"OOB Score: {self.dtmodel.oob_score_:.4f}")
        return self.dtmodel

    def evaluate_with_optimal_threshold(self):
        print("\n" + "=" * 70)
        print("THRESHOLD OPTIMIZATION & EVALUATION")
        print("=" * 70)

        proba = self.dtmodel.predict_proba(self.X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(self.y_test, proba)
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_thresh = thresholds[best_idx]

        y_pred_default = (proba >= 0.5).astype(int)
        y_pred_best = (proba >= best_thresh).astype(int)

        auc = roc_auc_score(self.y_test, proba)
        acc_default = accuracy_score(self.y_test, y_pred_default)
        acc_best = accuracy_score(self.y_test, y_pred_best)

        print(f"Optimal threshold: {best_thresh:.4f} (default=0.5)")
        print(f"  At this threshold: TPR={tpr[best_idx]:.4f}, FPR={fpr[best_idx]:.4f}")
        print(f"AUC-ROC: {auc:.4f}")
        print(f"Accuracy @0.5: {acc_default:.4f} ({acc_default * 100:.2f}%)")
        print(f"Accuracy @{best_thresh:.4f}: {acc_best:.4f} ({acc_best * 100:.2f}%)")

        print("\nClassification report (optimal threshold):")
        print(classification_report(self.y_test, y_pred_best, target_names=['Non-Planet', 'Planet'], digits=4,
                                    zero_division=0))

        self.y_pred = y_pred_best
        self.proba = proba
        self.best_thresh = best_thresh
        return y_pred_best, proba, best_thresh, (fpr, tpr, thresholds)

    def plot_confusion_matrix_image(self, foldername='dt_model'):
        cm = confusion_matrix(self.y_test, self.y_pred)
        fig = plt.figure(figsize=(6, 5))
        ax = plt.gca()
        im = ax.imshow(cm, interpolation='nearest')
        ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(2),
               yticks=np.arange(2),
               xticklabels=['Non-Planet', 'Planet'],
               yticklabels=['Non-Planet', 'Planet'],
               xlabel='Predicted', ylabel='True',
               title=f'Confusion Matrix (threshold={self.best_thresh:.3f})')
        total = cm.sum()
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                count = cm[i, j]
                pct = (count / total * 100) if total > 0 else 0.0
                ax.text(j, i, f"{count}\n({pct:.1f}%)", ha='center', va='center')
        plt.tight_layout()
        imgpath = self.save_path + '/' + foldername + '/confusion_matrix_dt.png'
        plt.savefig(imgpath, dpi=300)
        print(f"Saved: {imgpath}")
        plt.close(fig)

    def plot_roc_curve(self, foldername='dt_model'):
        fpr, tpr, _ = roc_curve(self.y_test, self.proba)
        auc = roc_auc_score(self.y_test, self.proba)
        fig = plt.figure(figsize=(6, 5))
        ax = plt.gca()
        ax.plot(fpr, tpr, linewidth=2)
        ax.plot([0, 1], [0, 1], linestyle='--')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve (AUC={auc:.4f})')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        imgpath = self.save_path + '/' + foldername + '/roc_curve_dt.png'
        plt.savefig(imgpath, dpi=300)
        print(f"Saved: {imgpath}")
        plt.close(fig)

    def plot_pr_curve(self, foldername='dt_model'):
        precision, recall, _ = precision_recall_curve(self.y_test, self.proba)
        ap = average_precision_score(self.y_test, self.proba)
        fig = plt.figure(figsize=(6, 5))
        ax = plt.gca()
        ax.plot(recall, precision, linewidth=2)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'Precision-Recall Curve (AP={ap:.4f})')
        ax.grid(alpha=0.3)
        plt.tight_layout()
        imgpath = self.save_path + '/' + foldername + '/pr_curve_dt.png'
        plt.savefig(imgpath, dpi=300)
        print(f"Saved: {imgpath}")
        plt.close(fig)

    def plot_probability_histograms(self, foldername='dt_model'):
        fig = plt.figure(figsize=(6, 5))
        ax = plt.gca()
        ax.hist(self.proba[self.y_test == 0], bins=30, alpha=0.6, label='Non-Planet', density=True)
        ax.hist(self.proba[self.y_test == 1], bins=30, alpha=0.6, label='Planet', density=True)
        ax.set_xlabel('Predicted Probability (class=1)')
        ax.set_ylabel('Density')
        ax.set_title('Predicted Probability Distributions by Class')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        imgpath = self.save_path + '/' + foldername + '/probability_hist_dt.png'
        plt.savefig(imgpath, dpi=300)
        print(f"Saved: {imgpath}")
        plt.close(fig)

    def plot_lightcurve_sample(self, idx, save_prefix='sample_lightcurve_dt', foldername='dt_model'):
        # Make a single-figure plot for one sample (no subplots)
        x_std = self.X_test_orig[idx].reshape(1, -1)
        if self.scaler is not None:
            x_orig = self.scaler.inverse_transform(x_std).flatten()
            yerr = self.X_err_test[idx]
        else:
            x_orig = x_std.flatten()
            yerr = self.X_err_test[idx]

        fig = plt.figure(figsize=(10, 4))
        ax = plt.gca()
        ax.errorbar(np.arange(len(x_orig)), x_orig, yerr=yerr, fmt='o', markersize=2, alpha=0.6)
        ax.axhline(np.median(x_orig), linestyle='--', linewidth=1)
        ax.set_xlabel('Time Bin')
        ax.set_ylabel('Flux')

        toi = self.metadata_test.loc[idx, 'toi_name']
        tic = self.metadata_test.loc[idx, 'tic']
        disp = self.metadata_test.loc[idx, 'disp']
        sector = self.metadata_test.loc[idx, 'sector']

        tstr = f'TOI {toi} (TIC {tic}, {disp}) - Sector {sector}'
        if self.proba is not None and self.y_test is not None and self.y_pred is not None:
            pred_str = 'Transit' if self.y_pred[idx] == 1 else 'Non-Transit'
            true_str = 'Transit' if self.y_test[idx] == 1 else 'Non-Transit'
            tstr += f'\nTrue: {true_str} | Pred: {pred_str} (p={self.proba[idx]:.3f})'

        ax.set_title(tstr)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        path = f"{save_prefix}_{idx}.png"
        path = self.save_path + '/' + foldername + '/' + path
        plt.savefig(path, dpi=300)
        print(f"Saved: {path}")
        plt.close(fig)

    def make_statistic_plots(self, foldername='dt_model'):
        """
        Outputs four statistic plots to desired folder
        Parameters
        ----------
        foldername: str
        """
        if not os.path.exists(self.save_path + '/' + foldername + '/'):
            os.makedirs(self.save_path + '/' + foldername + '/')
        self.plot_confusion_matrix_image(foldername)
        self.plot_roc_curve(foldername)
        self.plot_pr_curve(foldername)
        self.plot_probability_histograms(foldername)

        num_samples = min(4, len(self.X_test_orig))
        idxs = np.random.choice(len(self.X_test_orig), num_samples, replace=False)
        for i in idxs:
            self.plot_lightcurve_sample(i, save_prefix='sample_lightcurve_dt', foldername=foldername)

    def save_model(self, foldername='dt_model'):
        """
        Saves trained model to a desired folder
        Parameters
        ----------
        foldername: str
        """
        if not os.path.exists(self.save_path + '/' + foldername + '/'):
            os.makedirs(self.save_path + '/' + foldername + '/')
        modelpath = self.save_path + '/' + foldername
        joblib.dump(self.dtmodel, modelpath + '/tess_dt_model.joblib')
        np.save(modelpath + '/dt_optimal_threshold.npy', self.best_thresh)
        print("Saved: {0:s}/tess_dt_model.joblib, {1:s}/dt_optimal_threshold.npy".format(
            modelpath, modelpath))

    def load_trained_model(self):
        """
        Loads a trained model, saving it under self.dtmodel
        Returns
        -------
        Trained DT Model (as object) and optimal or default probability threshold
        """
        model = joblib.load(self.model_path + '/tess_dt_model.joblib')
        try:
            thresh = np.load(self.model_path + '/dt_optimal_threshold.npy')
        except:
            thresh = 0.5 # Just use 0.5 if no optimal threshold file

        self.dtmodel = model
        self.best_thresh = thresh
        return self.dtmodel, self.best_thresh

    def load_eval_data(self):
        """
        Loads TESS data in CSV format to be evaluated by a trained DT model
        Returns
        -------
        fluxes and label, as arrays
        """
        df = pd.read_csv(self.data_path)
        flux_cols = [c for c in df.columns if c.startswith('flux_') and not c.startswith('flux_err')]
        fluxes = df[flux_cols].values
        label = df['label'].values
        self.fluxes = fluxes
        self.label = label
        return self.fluxes, self.label

    def predict_transit(self):
        """
        Given loaded evaluation data, predicts whether each row records a transit
        Returns
        -------
        Output predictions for each data row, with corresponding probabilities
        """
        probs = self.dtmodel.predict_proba(self.fluxes)
        outputProbs = np.zeros(np.shape(probs)[0])
        self.prediction = (probs[:,1] >= self.best_thresh)
        for i in range(np.shape(probs)[0]):
            if self.prediction[i] == True:
                outputProbs[i] = probs[i,1]
            else:
                outputProbs[i] = probs[i,0]
        self.probability = outputProbs
        return self.prediction, self.probability

    def evaluate_model(self):
        """
        Evaluate model on TESS data, printing model predictions, corresponding probabilities, and the optimal
        probability threshold
        """
        if self.dtmodel == False:
            try:
                print("No model initialized, attempting to load a pretrained model")
                self.load_trained_model()
            except:
                print("No initialized or pretrained model found, please add or generate one")
        try:
            self.load_eval_data()
            preds, probs = self.predict_transit()
            print('Prediction: ' + str(preds))
            print('Probability: ' + str(probs))
            print('Best Threshold: ' + str(self.best_thresh))
        except:
            print("No data found")

    def run(self):
        self.load_data()
        self.build_decision_tree()
        self.train_model()
        self.evaluate_with_optimal_threshold()
        return self.best_thresh

