import sys
import pandas as pd
from pathlib import Path
from sklearn.model_selection import(
    train_test_split,
    cross_validate,
    StratifiedKFold)
from sklearn.metrics import(
    accuracy_score,
    f1_score)
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def split_data(X, y, test_size=0.2, random_state=42):
    """Stratified train/test split.
       Return X_train, X_test, y_train, y_test.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,y,
        test_size=test_size,
        random_state=random_state,
        stratify=y)
    return X_train, X_test, y_train, y_test

def get_baseline_score(X_train, y_train, X_test, y_test, strategy):
    """
    Return baseline score from DummyClassifier
        Parameters:
            Train set: X_train, y_train
            Test set: X_test, y_test
            strategy: choose one of the strategy from DummyClassifier
    """
    baseline = DummyClassifier(strategy=strategy, random_state=42)
    baseline.fit(X_train, y_train)
    return baseline.score(X_test, y_test)

def evaluate_models(models_dict, X_train, y_train, n_splits=5,
                    needs_scaling=('knn', 'svm'), random_state=42,
                    output_path=None):
    """
    Run cross validation and compute accuracy/f1_macro score for training models
        Parameters:
            models_dict: a dict of multiple models
            train set: X_train, y_train
            cv: n_splits
    Return a DataFrame and export to .csv file (optional)
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows = {}
    for name, model in models_dict.items():
        steps = []
        if name in needs_scaling:
            steps.append(('scaler', StandardScaler()))
        steps.append(('model', model))
        pipe = Pipeline(steps)

        res = cross_validate(pipe, X_train, y_train, cv=cv,
                             scoring=['accuracy', 'f1_macro'],
                             return_train_score=True)
        rows[name] = {
            'val_acc_mean': res['test_accuracy'].mean(),
            'val_acc_std': res['test_accuracy'].std(),
            'val_f1_mean': res['test_f1_macro'].mean(),
            'val_f1_std': res['test_f1_macro'].std(),
            'train_f1_mean': res['train_f1_macro'].mean(),
        }

    results_df = pd.DataFrame(rows).T.sort_values('val_f1_mean', ascending=False)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_path, index_label='model')
    return results_df

def evaluate_on_test(model, X_test, y_test, name=None):
    """
        Return a DataFrame with accuracy and f1_macro on the test set.
    """
    y_pred = model.predict(X_test)
    name = name or type(model).__name__
    return pd.DataFrame(
        {'accuracy_test_set': [accuracy_score(y_test, y_pred)],
        'f1_macro_test_set': [f1_score(y_test, y_pred, average='macro')]},
        index=[name],
    )

if __name__ == "__main__":
    import tempfile
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier

    X,y = make_classification(n_samples=300, n_features=6, n_informative=4,
                              n_classes=3, random_state=0)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    y = pd.Series(y)

    models = {
        "dummy": DummyClassifier(strategy="uniform", random_state=42),
        "knn": KNeighborsClassifier(),
        "random_forest": RandomForestClassifier(random_state=42)
    }

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "results.csv"
        df = evaluate_models(models, X, y, output_path=out)

        assert set(df.index) == set(models), "models names do not match"
        assert {"val_f1_mean", "val_acc_mean", "train_f1_mean"} <= set(df.columns), "missing columns"
        assert df["val_f1_mean"].between(0,1).all(), "scores outside [0,1]"
        assert df["val_f1_mean"].is_monotonic_decreasing, "table is not sorted"
        assert df.loc["random_forest", "val_f1_mean"] > df.loc["dummy", "val_f1_mean"], "real model should beat dummy"
        assert out.exists(), "csv was not found"
        assert pd.read_csv(out, index_col="model").shape == df.shape, "csv shape differs"

    assert isinstance(models["knn"], KNeighborsClassifier), "models dict was modified"
    assert not isinstance(models['knn'], Pipeline)

# ------ Split data ---------
X_tr, X_te, y_tr, y_te = split_data(X,y)
assert len(X_tr) + len(X_te) == len(X)
assert set(X_tr.index).isdisjoint(X_te.index), "train and test overlap"
assert abs(y_te.value_counts(normalize=True) - y.value_counts(normalize=True)).max() < 0.02, "not stratified"
X_tr2, X_te2, _, _ = split_data(X,y)
assert X_tr.index.equals(X_tr2.index), "split is not reproducible"

# ------- Evaluate on test set -------
tree = DecisionTreeClassifier(random_state=42).fit(X_tr, y_tr)
res = evaluate_on_test(tree, X_te, y_te)
assert list(res.columns) == ["accuracy_test_set", "f1_macro_test_set"]
assert res.shape == (1,2)
assert res.index[0] == "DecisionTreeClassifier"
assert ((res >= 0) & (res <= 1)).all().all(), "scores outside [0,1]"
assert evaluate_on_test(tree, X_tr, y_tr)["accuracy_test_set"].iloc[0] == 1.0, "a tree should memorise its training data"
maj = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
acc_maj = evaluate_on_test(maj, X_te, y_te)["accuracy_test_set"].iloc[0]
assert abs(acc_maj - y_te.value_counts(normalize=True).max()) < 1e-9

print("All checks passed")
    