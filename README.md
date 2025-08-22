# Cash Flow Prediction

Luigi, MLflow を用いて再現性の高い実験管理をしつつ、AutoGluon でモデル探索 (AutoML) を実施する

```bash
your-project/
├── compose.yml                  # 既存: MLflow(+Postgres/MinIO) サーバ
├── .env                         # 追記: MLFLOW/MinIO など環境変数
├── .env.mlflow_client           # 追記: MLFLOW/MinIO などClient側の環境変数
├── pyproject.toml               # 依存は uv
├── README.md
├── Makefile                     # よく使うコマンド
├── configs/
│   ├── base.yml                 # 共通設定（パス/特徴量/評価指標など）
│   ├── data.yml                 # 入出力データのスキーマ/前処理設定
│   ├── model_autogluon.yml      # AutoGluon用のfit/presets等
│   ├── model_custom_lgbm.yml    # カスタム(LightGBMなど)のハイパラ
│   └── backtest/
│       └── daily_4x2.yml        # スライディングウィンドウ定義（例：4訓練×2検証）
├── data/
│   ├── raw/                     # 生データ (train.csv等)
│   ├── interim/                 # 中間生成物（クリーニング後）
│   ├── processed/               # 特徴量生成後
│   ├── features/                # 追加特徴量キャッシュ
│   ├── predictions/             # 予測出力
│   └── models/                  # 学習済みモデルのローカル保存先
├── notebooks/                   # 探索用
├── scripts/
│   ├── run_pipeline.sh          # Luigi実行の薄いWrapper
│   └── backtest.sh              # バックテスト一括実行
└── src/
    ├── __init__.py
    ├── settings.py              # Pydantic Settingsで .env と configs/* を集約
    ├── utils/
    │   ├── logging.py
    │   ├── metrics.py           # RMSE/MAE/R2/分類指標 等
    │   └── mlflow_utils.py      # 便利ロガー、artifact保存
    ├── data/
    │   ├── io.py                # Polars入出力・型推定・検証
    │   ├── preprocess.py        # 欠損/外れ値/エンコーディング
    │   └── split.py             # スライディングウィンドウ/時系列分割
    ├── features/
    │   └── build.py             # 特徴量生成（集計/ラグ/差分/ローリング等）
    ├── models/
    │   ├── autogluon_train.py   # AutoGluonのfit/predict/成果物保存
    │   ├── autogluon_pyfunc.py  # MLflow pyfuncラッパ（Predictorを登録）
    │   ├── custom/
    │   │   ├── lgbm_train.py    # 例: LightGBM パイプライン
    │   │   └── xgb_train.py     # 例: XGBoost パイプライン
    │   └── registry.py          # MLflow Model Registry 登録/昇格
    └── pipeline/
        ├── tasks_base.py        # Luigi共通Base（MLflow開始/終了・入出力）
        ├── tasks_data.py        # 取込→前処理→特徴量
        ├── tasks_split.py       # 時系列分割（特定foldを吐く）
        ├── tasks_train.py       # AutoGluon/Custom を並列で学習
        ├── tasks_eval.py        # 検証/テスト評価→MLflowに記録
        ├── tasks_register.py    # ベストモデルの登録/昇格
        └── cli.py               # Luigiエントリ（Target Taskを指定）

```

## About AutoML

- https://openml.github.io/automlbenchmark/frameworks.html

## Rule

- uv を使う
- データ加工処理は polars を使う
