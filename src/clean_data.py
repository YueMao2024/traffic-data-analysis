from pathlib import Path
from typing import Union

import pandas as pd


PROCESSED_DATA_PATH = Path("data/processed/traffic_cleaned.csv")


def clean_traffic_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    清洗交通数据，处理时间字段、缺失值、重复值和异常值。

    参数：
        df: 原始交通数据
    返回：
        cleaned_df: 清洗后的交通数据
    """
    cleaned_df = df.copy()

    # 节假日字段中的缺失值表示普通日期，这里统一填充为 None
    cleaned_df["holiday"] = cleaned_df["holiday"].fillna("None")

    # 转换时间字段，无法解析的时间会变成缺失值并在后续删除
    cleaned_df["date_time"] = pd.to_datetime(cleaned_df["date_time"], errors="coerce")
    cleaned_df = cleaned_df.dropna(subset=["date_time"])

    # 删除完全重复的数据行，避免同一时刻重复记录影响模型
    cleaned_df = cleaned_df.drop_duplicates()

    # 保留合理范围内的数值，减少极端异常值对模型训练的干扰
    cleaned_df = cleaned_df[cleaned_df["traffic_volume"].between(0, 10000)]
    cleaned_df = cleaned_df[cleaned_df["temp"].between(150, 330)]
    cleaned_df = cleaned_df[cleaned_df["rain_1h"].between(0, 200)]
    cleaned_df = cleaned_df[cleaned_df["snow_1h"].between(0, 10)]
    cleaned_df = cleaned_df[cleaned_df["clouds_all"].between(0, 100)]

    cleaned_df = cleaned_df.sort_values("date_time").reset_index(drop=True)
    return cleaned_df


def save_cleaned_data(df: pd.DataFrame, output_path: Union[str, Path] = PROCESSED_DATA_PATH) -> None:
    """
    保存清洗后的数据。
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"清洗后数据已保存：{output_path}")
