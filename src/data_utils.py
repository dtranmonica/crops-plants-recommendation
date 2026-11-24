from math import ceil
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid')


def load_data(file_path):
    """
    Read a csv file into a dataframe; raise FileNotFoundError if it does not exist.

    Parameter: file_path (str or Path)
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File cannot be found at: {path}")
    return pd.read_csv(path)


def get_quality_report(df):
    """
    Return basic data quality information:

    Parameter: df (DataFrame)
    Return: dict with n_rows, n_cols, n_duplicates and per-column DataFrame
            (dtype, n_missing, pct_missing, n_unique, n_zero)
    """
    columns = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_missing": df.isna().sum(),
        "pct_missing": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(),
        "n_zero": (df == 0).sum(),
    })
    return {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "n_duplicates": int(df.duplicated().sum()),
        "columns": columns,
    }


def export_quality_report(report, output_path):
    """
    Save the report from get_quality_report to a .csv or .md file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = report["columns"]

    if output_path.suffix == ".csv":
        table.to_csv(output_path, index_label="column")
    elif output_path.suffix == ".md":
        lines = [
            "# Data quality report",
            "",
            f"- Rows: {report['n_rows']}",
            f"- Columns: {report['n_cols']}",
            f"- Duplicated rows: {report['n_duplicates']}",
            "",
            "| column | " + " | ".join(table.columns) + " |",
            "|" + "---|" * (len(table.columns) + 1),
       ]
        for name, row in table.iterrows():
            lines.append(f"| {name} | " + " | ".join(str(v) for v in row) + " |")
        output_path.write_text("\n".join(lines) + "\n")
    else:
        raise ValueError(f"Unsupported format: {output_path.suffix} (use .csv or .md)")
    return output_path


def plot_boxplot(data, features, ncols=3, save_path = None):
    """
    Draw one boxplot per feature in a grid; optionally save the figure.
    """
    nrows = ceil(len(features)/ncols)
    fig,axes = plt.subplots(nrows, ncols, figsize = (12, 3 * nrows), squeeze=False)
    axes = axes.flatten()
    
    for ax, col in zip(axes, features):
        sns.boxplot(data=data, x=col, ax=ax, color='skyblue', 
                    flierprops={'marker':'o', 'alpha':0.5})
        ax.set_title(f"Distribution of {col}", fontsize=12, weight='bold')

    for ax in axes[len(features):]:
        fig.delaxes(ax)

    fig.suptitle("Feature Distribution and Outlier Analysis", fontsize=16, weight='bold', y=1)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()

def split_features_target(df, target):
    """ Split a DataFrame into X (features) and y (the target column).
    """
    if target not in df.columns:
        raise KeyError(f"Column '{target}' not found. Available: {list(df.columns)}")
    
    X = df.drop(columns=[target])
    y = df[target]
    return X,y

if __name__ == "__main__":
    tiny = pd.DataFrame({"a": [1,0,0], "b":[None, 2.0, 3.0], "label": ["x", "y", "y"]})
    X, y = split_features_target(tiny, "label")
    assert list(X.columns) == ["a", "b"] and y.tolist() == ["x", "y", "y"]
    rep = get_quality_report(tiny)
    assert rep["n_rows"] == 3 and rep["n_cols"] == 3
    assert rep["n_duplicates"] == 0
    assert rep["columns"].loc["b", "n_missing"] == 1
    assert rep["columns"].loc["a", "n_zero"] == 2
    try:
        load_data("Not exist.csv")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("FileNotFoundError was expected")
    print("All checks passed")

   

