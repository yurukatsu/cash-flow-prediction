import datetime
from typing import Dict, List

import polars as pl
from dateutil.parser import parse

from src.settings import BacktestStrategyParams


def split_data(
    df: pl.DataFrame, params: BacktestStrategyParams
) -> List[Dict[str, datetime.date]]:
    """
    Calculate the train/validation split dates.

    :param df: The input DataFrame.
    :type df: polars.DataFrame
    :param params: The backtest strategy parameters.
    :type params: BacktestStrategyParams
    :return: A list of dictionaries containing the split dates.
    :rtype: List[Dict[str, datetime.date]]
    """
    splits = []

    backtest_end_date = parse(params.backtest_end_date).date()
    min_data_date = df.select(pl.col(params.date_col).min()).item()
    current_val_end = pl.lit(backtest_end_date, dtype=pl.Date)

    for i in range(params.n_splits):
        val_end_date = current_val_end.cast(pl.Date).dt.to_python()
        val_start_date = (
            current_val_end.dt.offset_by(f"-{params.val_period}")
            .cast(pl.Date)
            .dt.to_python()
        )
        train_end_date = (
            pl.lit(val_start_date, dtype=pl.Date)
            .dt.offset_by(f"-{params.gap_period}")
            .cast(pl.Date)
            .dt.to_python()
        )
        train_start_date = min_data_date
        splits.append(
            {
                "fold": i,
                "train_start": train_start_date,
                "train_end": train_end_date,
                "val_start": val_start_date,
                "val_end": val_end_date,
            }
        )

        current_val_end = pl.lit(train_end_date, dtype=pl.Date)

    return sorted(splits, key=lambda x: x["fold"], reverse=True)
