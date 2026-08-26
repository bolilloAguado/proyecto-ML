import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from agente import explain_prediction
from flask import Flask, redirect, render_template, request, session, jsonify, url_for
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "bases de datos"
MODELS_DIR = BASE_DIR / "modelos"
PLOTS_DIR = BASE_DIR / "static" / "plots"

MODELS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = "entrenamiento_ml_secret_key"

def list_csv_files():
    if not DATASETS_DIR.exists():
        return []
    return sorted([p.name for p in DATASETS_DIR.glob("*.csv")])

def list_model_files():
    if not MODELS_DIR.exists():
        return []
    return sorted([p.name for p in MODELS_DIR.glob("*.joblib")])

def sanitize_name(value):
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in value)
    return safe.strip("._") or "dataset"

def detect_target_column(df):
    for column in reversed(df.columns):
        if not pd.api.types.is_numeric_dtype(df[column]):
            return column
    for column in reversed(df.columns):
        if df[column].nunique() <= max(10, len(df) // 5):
            return column
    return df.columns[-1]

def prepare_classification_data(df):
    target_col = detect_target_column(df)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_encoded = pd.get_dummies(X, drop_first=False)
    return X_encoded, y, target_col

def evaluate_classification(model, X_test, y_test, labels):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred, labels=labels).tolist()
    return {
        "type": "classification",
        "accuracy": round(float(accuracy), 4),
        "report": classification_report(y_test, y_pred),
        "confusion_matrix": matrix,
        "classes": [str(item) for item in labels],
        "report_dict": report,
    }

def find_best_k(X):
    n_samples = len(X)
    max_k = min(10, max(2, n_samples - 1))
    if n_samples < 3:
        raise ValueError("El dataset debe tener al menos 3 filas para K-Means.")

    wcss = []
    for k in range(1, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X)
        wcss.append(model.inertia_)

    p1 = np.array([1, wcss[0]])
    p2 = np.array([max_k, wcss[-1]])
    distances = []
    for i, k in enumerate(range(1, max_k + 1)):
        p = np.array([k, wcss[i]])
        direction = p2 - p1
        point_delta = p1 - p
        cross_product = direction[0] * point_delta[1] - direction[1] * point_delta[0]
        distance = abs(cross_product) / np.linalg.norm(direction)
        distances.append(distance)

    best_k = list(range(1, max_k + 1))[int(np.argmax(distances))]
    return best_k, wcss

def save_training_plot(result, algorithm, dataset_name):
    plot_name = f"{algorithm}_{sanitize_name(dataset_name)}.png"
    plot_path = PLOTS_DIR / plot_name

    if result["type"] == "classification":
        matrix = np.array(result["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_title(f"Matriz de confusión - {algorithm.upper()}")
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_xticks(np.arange(len(result["classes"])))
        ax.set_yticks(np.arange(len(result["classes"])))
        ax.set_xticklabels(result["classes"], rotation=45, ha="right")
        ax.set_yticklabels(result["classes"])

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                ax.text(j, i, str(value), ha="center", va="center",
                        color="white" if value >= matrix.max() / 2 else "black")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    elif result["type"] == "clustering":
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(1, len(result["wcss"]) + 1), result["wcss"], "bo-", markersize=8)
        ax.set_xlabel("Número de clusters (k)")
        ax.set_ylabel("WCSS (Inercia)")
        ax.set_title(f"Método del codo - {algorithm.upper()}")
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    return plot_name

def train_algorithm(algorithm, dataset_name, holdout=0.3):
    dataset_path = DATASETS_DIR / dataset_name
    if not dataset_path.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {dataset_name}")

    df = pd.read_csv(dataset_path)
    if df.empty:
        raise ValueError("El dataset está vacío.")

    attributes = list(df.columns)

    if algorithm == "id3":
        X, y, target_col = prepare_classification_data(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=holdout, random_state=42, stratify=y
        )
        model = DecisionTreeClassifier(criterion="entropy", random_state=42)
        model.fit(X_train, y_train)

        result = evaluate_classification(model, X_test, y_test, model.classes_)
        model_path = MODELS_DIR / f"id3_{sanitize_name(dataset_name)}.joblib"
        joblib.dump({"model": model, "features": list(X.columns)}, model_path)
        
        result["model_name"] = model_path.name
        result["target_column"] = target_col
        result["dataset"] = dataset_name
        result["holdout"] = holdout
        result["attributes"] = attributes
        result["plot_filename"] = save_training_plot(result, "id3", dataset_name)
        return result

    if algorithm == "knn":
        X, y, target_col = prepare_classification_data(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=holdout, random_state=42, stratify=y
        )
        model = KNeighborsClassifier(n_neighbors=min(5, max(1, len(np.unique(y)))))
        model.fit(X_train, y_train)

        result = evaluate_classification(model, X_test, y_test, model.classes_)
        model_path = MODELS_DIR / f"knn_{sanitize_name(dataset_name)}.joblib"
        joblib.dump({"model": model, "features": list(X.columns)}, model_path)

        result["model_name"] = model_path.name
        result["target_column"] = target_col
        result["dataset"] = dataset_name
        result["holdout"] = holdout
        result["attributes"] = attributes
        result["plot_filename"] = save_training_plot(result, "knn", dataset_name)
        return result

    if algorithm == "kmeans":
        target_col = detect_target_column(df)
        features = df.drop(columns=[target_col]) if target_col in df.columns else df.copy()
        X = pd.get_dummies(features, drop_first=False)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        best_k, wcss = find_best_k(X_scaled)

        model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)

        sil_score = silhouette_score(X_scaled, labels) if best_k > 1 and len(X_scaled) > 2 else None
        cluster_counts = pd.Series(labels).value_counts().sort_index().to_dict()

        result = {
            "type": "clustering",
            "dataset": dataset_name,
            "target_column": target_col,
            "best_k": best_k,
            "inertia": round(float(model.inertia_), 4),
            "silhouette_score": round(float(sil_score), 4) if sil_score is not None else None,
            "cluster_counts": {str(k): int(v) for k, v in cluster_counts.items()},
            "wcss": [round(float(v), 4) for v in wcss],
            "model_name": f"kmeans_{sanitize_name(dataset_name)}.joblib",
        }

        result["plot_filename"] = save_training_plot(result, "kmeans", dataset_name)
        model_path = MODELS_DIR / result["model_name"]
        joblib.dump({"model": model, "scaler": scaler, "features": list(X.columns)}, model_path)
        return result

    raise ValueError("Algoritmo no válido.")

# === RUTAS ===

@app.route("/")
def index():
    return render_template(
        "index.html",
        csv_files=list_csv_files(),
        selected_dataset=session.get("selected_dataset"),
        selected_algorithm=session.get("selected_algorithm"),
        selected_holdout=session.get("last_result", {}).get("holdout", 0.3),
        result=session.get("last_result"),
    )

@app.route("/use_dataset", methods=["POST"])
def use_dataset():
    dataset = request.form.get("dataset", "")
    if dataset:
        session["selected_dataset"] = dataset
    return redirect(url_for("index"))

@app.route("/train", methods=["POST"])
def train():
    dataset_name = session.get("selected_dataset") or request.form.get("dataset")
    algorithm = request.form.get("algorithm")
    try:
        holdout = float(request.form.get("holdout", "30")) / 100
        if not 0.1 <= holdout <= 0.9:
            raise ValueError
    except (TypeError, ValueError):
        session["last_result"] = {"error": "El holdout debe estar entre 10% y 90%."}
        return redirect(url_for("index"))
    if not dataset_name:
        session["last_result"] = {"error": "Selecciona primero una base de datos."}
        return redirect(url_for("index"))
    if not algorithm:
        session["last_result"] = {"error": "Selecciona un algoritmo de entrenamiento."}
        return redirect(url_for("index"))

    session["selected_algorithm"] = algorithm

    try:
        result = train_algorithm(algorithm, dataset_name, holdout=holdout)
        session["last_result"] = result
    except Exception as exc:
        session["last_result"] = {"error": str(exc)}

    return redirect(url_for("index"))

# === VISTA Y ENDPOINTS DE CLASIFICACIÓN ===

@app.route("/clasificar")
def clasificar():
    return render_template("clasificar.html", model_files=list_model_files())

@app.route("/get_model_info/<model_name>")
def get_model_info(model_name):
    model_path = MODELS_DIR / model_name
    if not model_path.exists():
        return jsonify({"error": "Modelo no encontrado"}), 404
    
    saved_data = joblib.load(model_path)
    if isinstance(saved_data, dict) and "features" in saved_data:
        features = saved_data["features"]
    elif hasattr(saved_data, "feature_names_in_"):
        features = list(saved_data.feature_names_in_)
    else:
        features = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]

    return jsonify({"features": features})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        model_name = data.get("model_name")
        inputs = data.get("inputs", {})

        model_path = MODELS_DIR / model_name
        if not model_path.exists():
            return jsonify({"error": "Modelo no encontrado"}), 404

        saved_data = joblib.load(model_path)
        
        if isinstance(saved_data, dict):
            model = saved_data.get("model", saved_data)
            features = saved_data.get("features", list(inputs.keys()))
        else:
            model = saved_data
            features = list(inputs.keys())

        input_vector = [float(inputs[feat]) for feat in features]
        X_input = pd.DataFrame([input_vector], columns=features)

        if isinstance(saved_data, dict) and "scaler" in saved_data and saved_data["scaler"] is not None:
            X_input = saved_data["scaler"].transform(X_input)

        prediction = model.predict(X_input)[0]
        confidence = None
        if hasattr(model, "predict_proba"):
            confidence = float(np.max(model.predict_proba(X_input)[0]))
        explanation = explain_prediction(
            model=model,
            features=features,
            values=input_vector,
            prediction=prediction,
            confidence=confidence,
        )
        return jsonify({
            "success": True,
            "prediction": str(prediction),
            "confidence": round(confidence, 4) if confidence is not None else None,
            "explanation": explanation,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)