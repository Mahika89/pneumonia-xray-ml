"""Compare image classifiers on the official PneumoniaMNIST splits."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import shutil
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import hog
from threadpoolctl import threadpool_limits

from cnn import ChestCNN

URL = "https://zenodo.org/records/10519652/files/pneumoniamnist.npz"
SHA256 = "e1792d3f03751cb101e99f19a63b3c1941436c988665f47853417b05be250cd8"
SEED = 42


def load_data(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".part")
        try:
            with urlopen(URL, timeout=60) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
                raise ValueError("Downloaded dataset checksum mismatch.")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Dataset checksum mismatch.")
    with np.load(path, allow_pickle=False) as archive:
        return {split: (archive[f"{split}_images"], archive[f"{split}_labels"].ravel())
                for split in ("train", "val", "test")}


def features(images):
    pixels = images.reshape(len(images), -1).astype(np.float32) / 255
    gradients = np.array([hog(image, orientations=9, pixels_per_cell=(4, 4),
                              cells_per_block=(2, 2), block_norm="L2-Hys")
                          for image in images])
    intensity = np.array([np.histogram(image, bins=16, range=(0, 256))[0]
                          for image in images], dtype=np.float32) / 784
    return {"pixels": pixels, "hog": gradients, "intensity": intensity}


def candidates():
    yield "Majority baseline", "pixels", {}, DummyClassifier(strategy="prior")
    yield "Compact CNN", "pixels", {"epochs": 16}, ChestCNN(seed=SEED)
    yield ("Histogram logistic regression", "intensity", {"C": 1.0},
           make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))
    for c in (0.01, 0.1, 1.0):
        yield ("Pixel logistic regression", "pixels", {"C": c},
               make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)))
    for leaf in (1, 5, 15):
        yield ("HOG extra trees", "hog", {"min_samples_leaf": leaf},
               ExtraTreesClassifier(n_estimators=250, min_samples_leaf=leaf, n_jobs=4,
                                    random_state=SEED))
    for representation in ("pixels", "hog"):
        for c in (0.3, 1.0, 3.0, 10.0):
            for gamma in ("scale", 0.001):
                yield (f"{representation.upper()} RBF SVM", representation, {"C": c, "gamma": gamma},
                       SVC(C=c, gamma=gamma, cache_size=512))


def scores(model, x):
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict_proba(x)[:, 1]


def cutoff(labels, predictions):
    fpr, tpr, thresholds = roc_curve(labels, predictions, drop_intermediate=False)
    eligible = np.flatnonzero(np.isfinite(thresholds))
    best = eligible[np.argmax(tpr[eligible] - fpr[eligible])]
    return float(thresholds[best])


def metrics(labels, predictions, threshold):
    binary = predictions >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, binary, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(labels, binary),
        "balanced_accuracy": balanced_accuracy_score(labels, binary),
        "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
        "roc_auc": roc_auc_score(labels, predictions),
        "average_precision": average_precision_score(labels, predictions),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def run(data, output):
    train_images, train_y = data["train"]
    val_images, val_y = data["val"]
    train_fingerprints = {image.tobytes() for image in train_images}
    keep = np.array([image.tobytes() not in train_fingerprints for image in val_images])
    val_images, val_y = val_images[keep], val_y[keep]
    train, val = features(train_images), features(val_images)
    best, trials = {}, []
    for name, representation, params, model in candidates():
        model.fit(train[representation], train_y)
        prediction = scores(model, val[representation])
        threshold = 0.5 if name == "Majority baseline" else cutoff(val_y, prediction)
        info = metrics(val_y, prediction, threshold)
        trials.append({"model": name, "parameters": json.dumps(params), "cutoff": threshold, **info})
        objective = (info["balanced_accuracy"], info["roc_auc"])
        if name not in best or objective > best[name][0]:
            best[name] = (objective, representation, model, threshold, params)
    selected = max(best, key=lambda name: best[name][0])
    print(f"Validation selected: {selected}", flush=True)

    test_images, test_y = data["test"]
    test = features(test_images)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, (roc, confusion) = plt.subplots(1, 2, figsize=(10.5, 4.9), layout="constrained")
    for name, (objective, representation, model, threshold, params) in best.items():
        prediction = scores(model, test[representation])
        info = metrics(test_y, prediction, threshold)
        rows.append({"model": name, "validation_selected": name == selected,
                     "val_balanced_accuracy": objective[0], "parameters": json.dumps(params),
                     "cutoff": threshold, **info})
        fpr, tpr, _ = roc_curve(test_y, prediction)
        roc.plot(fpr, tpr, label=f"{name} ({info['roc_auc']:.3f})")
        if name == selected:
            ConfusionMatrixDisplay.from_predictions(
                test_y, prediction >= threshold, labels=[0, 1],
                display_labels=["Normal", "Pneumonia"], ax=confusion, colorbar=False)
            confusion.set_title(f"Validation-selected model\n{name}")
    roc.set(title="Official test split ROC", xlabel="False positive rate", ylabel="Sensitivity")
    roc.grid(alpha=0.2)
    roc.legend(loc="lower right", fontsize=8)
    fig.savefig(output / "evaluation.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(trials).to_csv(output / "validation_trials.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "test_metrics.csv", index=False)
    fingerprints = {split: {image.tobytes() for image in images}
                    for split, (images, _) in data.items()}
    overlaps = {f"{a}/{b}": len(fingerprints[a] & fingerprints[b])
                for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    provenance = {
        "dataset_url": URL, "dataset_sha256": SHA256, "seed": SEED,
        "class_counts": {split: np.bincount(y).tolist() for split, (_, y) in data.items()},
        "exact_cross_split_image_matches": overlaps,
        "validation_size_after_deduplication": int(keep.sum()),
        "validation_selected_model": selected,
        "package_versions": {name: version(name) for name in
                             ("numpy", "pandas", "scipy", "scikit-learn", "scikit-image", "matplotlib", "threadpoolctl", "torch")},
    }
    (output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(pd.DataFrame(rows)[["model", "accuracy", "sensitivity", "specificity", "roc_auc"]]
          .round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pneumoniamnist.npz"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(load_data(args.data), args.output)


if __name__ == "__main__":
    main()
