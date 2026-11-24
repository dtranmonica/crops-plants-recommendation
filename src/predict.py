import joblib
from pathlib import Path
import numpy as np
import pandas as pd

def save_model(model, path):
    """
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path

def load_model(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path}")
    return joblib.load(path)

def predict_top_k(model, X_row, k=3):
    classes = model.classes_
    if not 1 <= k <= len(classes):
        raise ValueError(f"k must be between 1 and {len(classes)}, got {k}")
    if len(X_row) != 1:
        raise ValueError(f"X_row must have exactly 1 row, got {len(X_row)}")
    proba = model.predict_proba(X_row)[0]
    top_idx = np.argsort(proba)[::-1][:k]
    return [{"crop": str(classes[i]), "probability": float(proba[i])} for i in top_idx]

if __name__ == "__main__":
    import tempfile
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline

    FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    X, y = make_classification(n_samples=300, n_features=7, n_informative=5,
                               n_classes=5, random_state=0)
    X = pd.DataFrame(X, columns=FEATURES)
    y = pd.Series(["crop_" + str(v) for v in y])
    model = Pipeline([("model", RandomForestClassifier(n_estimators=50, random_state=42))]).fit(X,y)

    #save_model / load_model
    with tempfile.TemporaryDirectory() as tmp:
        saved = save_model(model, Path(tmp) / "sub" / "m.joblib")
        assert saved.exists(), "model file was not created"
        loaded = load_model(saved)
        assert (loaded.predict(X) == model.predict(X)).all(), "loaded model predicts differently"
        try:
            load_model(Path(tmp) / "missing.jiblib")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("FileNotFoundError was expected")

    #assertions for predict_top_k
    row = X.iloc[[0]]
    top3 = predict_top_k(model, row)
    proba = [item["probability"] for item in top3]
    assert len(top3) == 3, "should show top three"
    assert all(set(item) == {"crop", "probability"} for item in top3), "wrong keys"
    assert proba[0] >= proba[1] >= proba[2], "result is not in descending order"
    assert all(0 <= p <= 1 for p in proba), "probability outside [0,1]"
    assert sum(proba) <= 1.0 + 1e-6, "total probability is greater than 1"
    assert all(item["crop"] in set(model.classes_) for item in top3), "unknow crop name"
    assert top3[0]["crop"] == model.predict(row)[0], "top1 differs from predict()"
    assert len(predict_top_k(model, row, k=1)) == 1
    for bad in (dict(k=0), dict(k=99)):
        try:
            predict_top_k(model, row, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"ValueError expected for {bad}")
        try:
            predict_top_k(model, X.iloc[:2])
        except ValueError:
            pass
        else:
            raise AssertionError("ValueError expected for 2 rows")
        
    #check for real saved model (runs only if the file exists)
    real_path = Path("models/crop_rf.joblib")
    if real_path.exists():
        real = load_model(real_path)
        sample = pd.DataFrame([{"N": 90, "P": 42, "K": 50, "temperature": 20.879744,
                                "humidity": 82.005679, "ph": 6.502985, "rainfall": 202.935567}])
        print("real model top 3:", predict_top_k(real, sample))

    print("All checks passed")