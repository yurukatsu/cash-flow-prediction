import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent

class BacktestStrategyParams(BaseModel):
    """
    Parameters for the backtest strategy.
    """
    date_col: str = "date"
    n_splits: int = 5
    val_period: str
    gap_period: str = "0d"
    test_period: Optional[str] = None
    backtest_end_date: str

class BacktestStrategyConfig(BaseModel):
    """
    Configuration for the backtest strategy.
    """
    name: str
    params: BacktestStrategyParams


class Settings(BaseSettings):
    """
    Configuration for the entire application.
    """
    # Environment variables from .env
    mlflow_tracking_uri: str = Field(..., env="MLFLOW_TRACKING_URI")
    aws_access_key_id: str = Field(..., env="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str = Field(..., env="AWS_SECRET_ACCESS_KEY")
    aws_s3_endpoint_url: str = Field(..., env="MLFLOW_S3_ENDPOINT_URL")

    # Environment variables for project settings
    project_name: str = "DefaultProject"
    experiment_name: str = "DefaultExperiment"
    base_dir: Path = BASE_DIR

    # Nested settings
    backtest: BacktestStrategyConfig

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env.mlflow_client",
        env_file_encoding="utf-8",
        extra="ignore" # Ignore unknown fields
    )

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "Settings":
        """
        Load settings from a YAML file, and merge them with environment variables.
        """
        with open(yaml_path, "r") as f:
            yaml_config = yaml.safe_load(f)
        
        # BaseSettingsが.envを読み込み、その後YAMLの内容で上書きする
        return cls(**yaml_config)


@lru_cache
def get_settings(config_path: str | Path = "configs/base.yml") -> Settings:
    """
    Get the application settings.
    """
    settings = Settings.from_yaml(Path(config_path))
    return settings
