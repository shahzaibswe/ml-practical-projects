from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class HospitalData:
    X_train: np.ndarray
    X_valid: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_valid: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    feature_min: np.ndarray
    feature_max: np.ndarray
    scaler: StandardScaler


def load_hospital_data() -> HospitalData:
    dataset = load_breast_cancer()
    X_train, X_temp, y_train, y_temp = train_test_split(
        dataset.data, dataset.target, test_size=0.30, random_state=42, stratify=dataset.target
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    scaler = StandardScaler().fit(X_train)
    return HospitalData(
        X_train=scaler.transform(X_train),
        X_valid=scaler.transform(X_valid),
        X_test=scaler.transform(X_test),
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        feature_names=tuple(dataset.feature_names),
        target_names=tuple(dataset.target_names),
        feature_min=dataset.data.min(axis=0),
        feature_max=dataset.data.max(axis=0),
        scaler=scaler,
    )


def build_model(hidden_layers: str, activation: str, alpha: float, learning_rate: float, seed: int) -> MLPClassifier:
    layers = tuple(int(value.strip()) for value in hidden_layers.split(",") if value.strip())
    if not layers or any(layer <= 0 for layer in layers):
        raise ValueError("Hidden layers must be positive integers separated by commas.")
    return MLPClassifier(
        hidden_layer_sizes=layers,
        activation=activation,
        solver="adam",
        alpha=alpha,
        learning_rate_init=learning_rate,
        batch_size=32,
        max_iter=1,
        random_state=seed,
    )


def train_one_epoch(model: MLPClassifier, data: HospitalData, epoch: int) -> dict[str, float]:
    model.partial_fit(data.X_train, data.y_train, classes=np.array([0, 1]))
    train_probability = model.predict_proba(data.X_train)[:, 1]
    valid_probability = model.predict_proba(data.X_valid)[:, 1]
    return {
        "epoch": epoch,
        "train_loss": float(model.loss_),
        "validation_loss": float(log_loss(data.y_valid, valid_probability, labels=[0, 1])),
        "train_accuracy": float(accuracy_score(data.y_train, model.predict(data.X_train))),
        "validation_accuracy": float(accuracy_score(data.y_valid, model.predict(data.X_valid))),
    }


def evaluate_model(model: MLPClassifier, data: HospitalData) -> dict[str, object]:
    probability = model.predict_proba(data.X_test)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(data.y_test, prediction)),
        "roc_auc": float(roc_auc_score(data.y_test, probability)),
        "test_loss": float(log_loss(data.y_test, probability, labels=[0, 1])),
        "confusion_matrix": confusion_matrix(data.y_test, prediction, labels=[0, 1]),
    }
