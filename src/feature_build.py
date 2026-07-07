import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    构建交通预测所需特征。

    特征包括时间特征、天气特征、节假日特征、滞后流量特征和拥堵风险等级。
    """
    feature_df = df.copy()
    feature_df["date_time"] = pd.to_datetime(feature_df["date_time"])

    # 时间类特征
    feature_df["hour"] = feature_df["date_time"].dt.hour
    feature_df["dayofweek"] = feature_df["date_time"].dt.dayofweek
    feature_df["month"] = feature_df["date_time"].dt.month
    feature_df["is_weekend"] = feature_df["dayofweek"].isin([5, 6]).astype(int)
    feature_df["is_holiday"] = (feature_df["holiday"] != "None").astype(int)

    # 早晚高峰标识：7-9 点、16-18 点
    feature_df["is_morning_peak"] = feature_df["hour"].between(7, 9).astype(int)
    feature_df["is_evening_peak"] = feature_df["hour"].between(16, 18).astype(int)
    feature_df["is_peak_hour"] = (
        (feature_df["is_morning_peak"] == 1) | (feature_df["is_evening_peak"] == 1)
    ).astype(int)

    # 周期性时间特征，帮助模型理解一天内的循环规律
    feature_df["hour_sin"] = np.sin(2 * np.pi * feature_df["hour"] / 24)
    feature_df["hour_cos"] = np.cos(2 * np.pi * feature_df["hour"] / 24)
    feature_df["week_sin"] = np.sin(2 * np.pi * feature_df["dayofweek"] / 7)
    feature_df["week_cos"] = np.cos(2 * np.pi * feature_df["dayofweek"] / 7)

    # 温度从开尔文转换为摄氏度，便于分析和解释
    feature_df["temp_celsius"] = feature_df["temp"] - 273.15

    # 构建滞后特征，用前几个小时的流量预测下一小时
    feature_df["traffic_lag_1"] = feature_df["traffic_volume"].shift(1)
    feature_df["traffic_lag_2"] = feature_df["traffic_volume"].shift(2)
    feature_df["traffic_lag_24"] = feature_df["traffic_volume"].shift(24)
    feature_df["traffic_rolling_3"] = feature_df["traffic_volume"].shift(1).rolling(3).mean()
    feature_df["traffic_rolling_24"] = feature_df["traffic_volume"].shift(1).rolling(24).mean()

    # 预测目标：下一小时交通流量
    feature_df["target_next_hour_volume"] = feature_df["traffic_volume"].shift(-1)

    # 基于分位数构建拥堵风险等级，用于解决方案表达
    q50 = feature_df["traffic_volume"].quantile(0.50)
    q80 = feature_df["traffic_volume"].quantile(0.80)
    feature_df["risk_level"] = pd.cut(
        feature_df["traffic_volume"],
        bins=[-1, q50, q80, np.inf],
        labels=["low", "medium", "high"],
    )

    feature_df = feature_df.dropna().reset_index(drop=True)
    return feature_df


def get_model_columns() -> list[str]:
    """
    返回模型使用的特征列。
    """
    return [
        "temp_celsius",
        "rain_1h",
        "snow_1h",
        "clouds_all",
        "hour",
        "dayofweek",
        "month",
        "is_weekend",
        "is_holiday",
        "is_peak_hour",
        "hour_sin",
        "hour_cos",
        "week_sin",
        "week_cos",
        "traffic_lag_1",
        "traffic_lag_2",
        "traffic_lag_24",
        "traffic_rolling_3",
        "traffic_rolling_24",
    ]
