import marimo

__generated_with = "0.14.17"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return


@app.cell
def _():
    import polars as pl
    return (pl,)


@app.cell
def _(pl):
    df = pl.read_csv("./data/raw/train.csv", try_parse_dates=True)
    return (df,)


@app.cell
def _(df):
    df
    return


@app.cell
def _(df):
    df["dtBaseDate"].unique()
    return


@app.cell
def _(pl):
    TRUTHY = {"true","t","1","y","yes","真","True","TRUE","１","はい"}
    FALSY  = {"false","f","0","n","no","偽","False","FALSE","０","いいえ"}

    def _coerce_booleans(df: pl.DataFrame) -> pl.DataFrame:
        """Utf8 の真偽表現列を Boolean に変換（日本語の 真/偽 も対応）"""
        out = df.clone()
        for name, dtype in df.schema.items():
            if dtype == pl.Utf8:
                # サンプルで判定
                s = df[name].drop_nulls()
                if s.is_empty():
                    continue
                lower = s.str.to_lowercase()
                rate = (
                    lower.is_in(list(TRUTHY)).mean() +
                    lower.is_in(list(FALSY)).mean()
                )
                if rate >= 0.8:  # 8割以上が真偽語ならブール化
                    out = out.with_columns(
                        pl.when(pl.col(name).str.to_lowercase().is_in(list(TRUTHY)))
                          .then(True)
                          .when(pl.col(name).str.to_lowercase().is_in(list(FALSY)))
                          .then(False)
                          .otherwise(None)
                          .alias(name)
                          .cast(pl.Boolean)
                    )
        return out

    def _select_cols(df: pl.DataFrame, target: str):
        num_cols  = [c for c,t in df.schema.items() if t in (pl.Int8,pl.Int16,pl.Int32,pl.Int64,pl.UInt8,pl.UInt16,pl.UInt32,pl.UInt64,pl.Float32,pl.Float64) and c != target]
        bool_cols = [c for c,t in df.schema.items() if t == pl.Boolean]
        cat_cols  = [c for c,t in df.schema.items() if t in (pl.Utf8, pl.Categorical)]
        date_cols = [c for c,t in df.schema.items() if t in (pl.Date, pl.Datetime)]
        return num_cols, bool_cols, cat_cols, date_cols

    def _impute_scale_numeric(df: pl.DataFrame, cols: list[str]):
        """数値の欠損→中央値補完、標準化。fit用に stats も返す"""
        if not cols:
            return df, {}
        stats = (
            df.select(
                [pl.col(c).median().alias(f"{c}__med") for c in cols] +
                [pl.col(c).mean().alias(f"{c}__mean") for c in cols] +
                [pl.col(c).std().alias(f"{c}__std")   for c in cols]
            )
            .to_dicts()[0]
        )
        exprs = []
        for c in cols:
            med  = stats[f"{c}__med"]
            mu   = stats[f"{c}__mean"]
            std  = stats[f"{c}__std"] or 1.0
            exprs += [
                pl.col(c).fill_null(med).alias(c),
                ((pl.col(c).fill_null(med) - mu) / std).alias(f"{c}__z"),
            ]
        scaled = df.with_columns(exprs)
        return scaled, stats

    def _impute_booleans(df: pl.DataFrame, cols: list[str]):
        """ブールの欠損→False、int化用の派生列も用意"""
        if not cols:
            return df
        return df.with_columns(
            *[pl.col(c).fill_null(False).alias(c) for c in cols],
            *[(pl.col(c).fill_null(False).cast(pl.Int8).alias(f"{c}__i")) for c in cols]
        )

    def _encode_categoricals(df: pl.DataFrame, cols: list[str], onehot_max_card: int = 200):
        """
        低~中カーディナリティ: One-Hot
        高カーディナリティ:   64bitハッシュ（安定）に圧縮
        """
        if not cols:
            return df, {"onehot_cols": [], "hash_cols": [], "levels": {}}

        artifacts = {"onehot_cols": [], "hash_cols": [], "levels": {}}
        out = df

        for c in cols:
            # ユニーク数（多過ぎると OHE は厳しい）
            nunique = int(df.select(pl.col(c).n_unique()).item())
            col_nonnull = pl.col(c).fill_null("Missing")

            if nunique <= onehot_max_card:
                # レベル固定（transformでも同順で OHEできるよう保存）
                levels = df.select(col_nonnull.unique().sort()).to_series().to_list()
                artifacts["levels"][c] = levels
                artifacts["onehot_cols"].append(c)
                # OHE
                out = out.with_columns(col_nonnull.alias(c))
                out = out.to_dummies(columns=[c])  # "c_<level>" 列が増える
            else:
                artifacts["hash_cols"].append(c)
                # 64bit ハッシュ特徴量
                out = out.with_columns(
                    pl.col(c).fill_null("Missing").hash(seed=0).alias(f"{c}__hash").cast(pl.Int64)
                )
        return out, artifacts

    def preprocess_polars(
        df: pl.DataFrame,
        target: str = "Flow",
        onehot_max_card: int = 200
    ):
        # 0) ターゲット分離
        assert target in df.columns, f"target '{target}' not found"
        y = df.select(pl.col(target))
        X = df.drop(target)

        # 1) 真偽正規化（Utf8→Boolean）
        X = _coerce_booleans(X)

        # 2) 列種別
        num_cols, bool_cols, cat_cols, date_cols = _select_cols(X, target=None)

        # 3) 日付派生（必要なら）
        # 例: 年/月/曜日フラグ（Datetimeのみ）
        if date_cols:
            derived = []
            for c in date_cols:
                if X.schema[c] == pl.Date:
                    derived += [pl.col(c).dt.weekday().alias(f"{c}__wday"),
                                pl.col(c).dt.month().alias(f"{c}__month"),
                                pl.col(c).dt.year().alias(f"{c}__year")]
                else:
                    derived += [pl.col(c).dt.weekday().alias(f"{c}__wday"),
                                pl.col(c).dt.month().alias(f"{c}__month"),
                                pl.col(c).dt.year().alias(f"{c}__year")]
            X = X.with_columns(derived)
            # 派生は数値なので num_cols に加える
            for c in list(X.columns):
                if c.endswith("__wday") or c.endswith("__month") or c.endswith("__year"):
                    num_cols.append(c)

        # 4) 数値の欠損補完+標準化（z-score）
        X, num_stats = _impute_scale_numeric(X, num_cols)

        # 5) ブール欠損→False & int派生
        X = _impute_booleans(X, bool_cols)

        # 6) 文字列・カテゴリの欠損補完
        if cat_cols:
            X = X.with_columns(*[pl.col(c).fill_null("Missing").alias(c) for c in cat_cols])

        # 7) One-Hot / Hash エンコード
        X, cat_art = _encode_categoricals(X, cat_cols, onehot_max_card=onehot_max_card)

        # 8) 使う列を整理
        #   - 数値: z標準化後の "__z" 列のみを採用（元の生値が欲しければ残してもOK）
        keep_num_z = [f"{c}__z" for c in num_cols]
        keep_bool_i = [f"{c}__i" for c in bool_cols if f"{c}__i" in X.columns]
        keep_hash   = [f"{c}__hash" for c in cat_art["hash_cols"] if f"{c}__hash" in X.columns]
        # OHE列は X.to_dummies により "col_level" の形で増殖済み。cat_cols自身は不要なら落とす
        drop_raw = [c for c in cat_cols if c in X.columns]

        selected_cols = [c for c in X.columns if c in keep_num_z or c in keep_bool_i or c in keep_hash or (c not in drop_raw)]
        X = X.select(selected_cols)

        artifacts = {
            "numeric_stats": num_stats,     # {col__med, col__mean, col__std}
            "onehot_levels": cat_art["levels"],
            "onehot_cols": cat_art["onehot_cols"],
            "hash_cols": cat_art["hash_cols"],
            "date_cols": date_cols,
            "bool_cols": bool_cols,
            "num_cols": num_cols,
            "target": target,
            "onehot_max_card": onehot_max_card,
        }
        return X, y, artifacts
    return (preprocess_polars,)


@app.cell
def _(df, preprocess_polars):
    X, y, artifacts = preprocess_polars(df) 
    return X, artifacts, y


@app.cell
def _(X, artifacts, y):
    from pathlib import Path

    import pandas as pd

    X_pd = X.to_pandas()
    y_pd = y.to_pandas().iloc[:,0]
    train_pd = pd.concat([X_pd, y_pd.rename("Flow")], axis=1)

    # 4) Chronological split (no shuffle)
    n = len(train_pd)
    holdout = 0.2
    split = int(n * (1 - holdout))
    train_data = train_pd.iloc[:split].copy()
    val_data   = train_pd.iloc[split:].copy()

    # 5) Fit AutoGluon
    from autogluon.tabular import TabularPredictor
    outdir = Path("./data/models/tmp/")
    outdir.mkdir(parents=True, exist_ok=True)

    predictor = TabularPredictor(label="Flow", problem_type="regression", path=str(outdir))
    predictor.fit(train_data=train_data, tuning_data=val_data,
                  presets="medium_quality", time_limit=600)

    # 6) Evaluate
    lb = predictor.leaderboard(val_data, silent=True)
    print("=== Leaderboard (validation) ===")
    print(lb)

    perf = predictor.evaluate(val_data)
    print("=== Metrics (validation) ===")
    print(perf)

    # 7) Save handy artifacts for inference-time preprocessing (optional)
    import json
    with open(outdir / "preprocess_artifacts.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, ensure_ascii=False, indent=2)

    print(f"\nModel and artifacts saved to: {outdir}")
    return json, outdir


@app.cell
def _(json, outdir):
    from pprint import pprint

    with open(outdir / "preprocess_artifacts.json", "r", encoding="utf-8") as _f:
        res = json.load(_f)

    pprint(res)
    return


@app.cell
def _(df, pl):
    df.filter(pl.col("dtBaseDate") >= "2025-01-01")
    return


app._unparsable_cell(
    r"""
    def train_test_splitter
    """,
    name="_"
)


if __name__ == "__main__":
    app.run()
