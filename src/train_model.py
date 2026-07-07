from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from feature_build import get_model_columns


MODEL_PATH = Path("outputs/traffic_volume_model.joblib")
METRICS_PATH = Path("outputs/model_metrics.csv")
PREDICTION_PATH = Path("outputs/prediction_result.csv")


def _evaluate_model(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """
    计算模型评估指标。
    """
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": rmse,
        "r2": r2_score(y_true, y_pred),
    }


def train_and_evaluate(feature_df: pd.DataFrame):
    """
    按时间顺序切分训练集和测试集，并训练预测模型。

    返回：
        best_model: 表现较好的模型
        metrics_df: 模型指标表
        prediction_df: 测试集预测结果
    """
    model_columns = get_model_columns()
    target_column = "target_next_hour_volume"

    split_index = int(len(feature_df) * 0.8)
    train_df = feature_df.iloc[:split_index]
    test_df = feature_df.iloc[split_index:]

    x_train = train_df[model_columns]
    y_train = train_df[target_column]
    x_test = test_df[model_columns]
    y_test = test_df[target_column]

    # 朴素基线用上一小时流量作为预测值，便于判断机器学习模型是否真的带来提升
    baseline_pred = x_test["traffic_lag_1"].to_numpy()
    baseline_metrics = _evaluate_model(y_test, baseline_pred)
    baseline_metrics["model"] = "lag_1_baseline"

    # 随机森林用于捕捉交通流量和时间、天气、高峰特征之间的非线性关系
    models = {
        "random_forest": RandomForestRegressor(
            n_estimators=50,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        ),
    }

    metrics = [baseline_metrics]
    predictions = {"lag_1_baseline": baseline_pred}
    for model_name, model in models.items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        model_metrics = _evaluate_model(y_test, y_pred)
        model_metrics["model"] = model_name
        metrics.append(model_metrics)
        predictions[model_name] = y_pred

    metrics_df = pd.DataFrame(metrics).sort_values("rmse").reset_index(drop=True)
    best_model_name = metrics_df.loc[0, "model"]
    best_model = models[best_model_name]

    prediction_df = test_df[["date_time", "traffic_volume", target_column, "risk_level"]].copy()
    prediction_df["predicted_next_hour_volume"] = predictions[best_model_name]
    prediction_df["model"] = best_model_name
    prediction_df["absolute_error"] = (
        prediction_df[target_column] - prediction_df["predicted_next_hour_volume"]
    ).abs()

    return best_model, metrics_df, prediction_df


def save_model_outputs(model: object, metrics_df: pd.DataFrame, prediction_df: pd.DataFrame) -> None:
    """
    保存模型、指标和预测结果。
    """
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    metrics_df.to_csv(METRICS_PATH, index=False)
    prediction_df.to_csv(PREDICTION_PATH, index=False)
    print(f"模型已保存：{MODEL_PATH}")
    print(f"模型指标已保存：{METRICS_PATH}")
    print(f"预测结果已保存：{PREDICTION_PATH}")
