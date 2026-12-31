
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skrebate import ReliefF
import numpy as np

def run_feature_search(X: np.ndarray, y: np.ndarray) -> None:
    # 1. Fixed 5-fold split for fair comparison across all combinations
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Use pure EEG features, excluding the last 2 demographic columns.
    X_eeg = X[:, :-2]

    # 2. Search grid: Kernels, C values, and Feature counts
    kernels = ["linear", "rbf"]
    c_values = [0.01, 0.1, 1, 10]
    feature_counts = [25]

    # Trackers: (mean_acc, std_acc, kernel, c, n)
    best_acc = (-1.0, float("inf"), None, None, None)
    best_std = (-1.0, float("inf"), None, None, None)
    best_both = (-1.0, float("inf"), None, None, None)

    # 3. Triple loop: Kernel -> C -> Feature count
    for kernel in kernels:
        print(f"\n========== Testing Kernel: {kernel.upper()} ==========")
        for c in c_values:
            for n in feature_counts:

                steps = [("scaler", StandardScaler())]

                # Only run ReliefF if selecting fewer than all available features.
                if n < X_eeg.shape[1]:
                    steps.append(("relief", ReliefF(n_features_to_select=n, n_neighbors=10)))

                steps.append(("svm", SVC(kernel=kernel, C=c)))
                model = Pipeline(steps)

                scores = cross_val_score(model, X_eeg, y, cv=cv, scoring="accuracy", n_jobs=-1)
                mean_acc = scores.mean()
                std_acc = scores.std()

                # 1. Best Accuracy (tie-break with lower std)
                if (mean_acc > best_acc[0]) or (np.isclose(mean_acc, best_acc[0]) and std_acc < best_acc[1]):
                    best_acc = (mean_acc, std_acc, kernel, c, n)

                # 2. Lowest Std (tie-break with higher accuracy)
                if (std_acc < best_std[1]) or (np.isclose(std_acc, best_std[1]) and mean_acc > best_std[0]):
                    best_std = (mean_acc, std_acc, kernel, c, n)

                # 3. Best Balance: highest conservative floor (mean - std)
                if (mean_acc - std_acc) > (best_both[0] - best_both[1]):
                    best_both = (mean_acc, std_acc, kernel, c, n)

    print("\n==================== FINAL WINNERS ====================")
    print(f"Best Accuracy -> Kernel={best_acc[2]}, C={best_acc[3]}, {best_acc[4]} features: {best_acc[0]*100:.2f}% (± {best_acc[1]*100:.2f}%)")
    print(f"Lowest Std    -> Kernel={best_std[2]}, C={best_std[3]}, {best_std[4]} features: {best_std[0]*100:.2f}% (± {best_std[1]*100:.2f}%)")
    print(f"Best Balance  -> Kernel={best_both[2]}, C={best_both[3]}, {best_both[4]} features: {best_both[0]*100:.2f}% (± {best_both[1]*100:.2f}%)")

