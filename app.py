from pathlib import Path
from typing import Tuple

import pandas as pd
import streamlit as st


FEATURE_PATH = Path("data/processed/traffic_features.csv")
PREDICTION_PATH = Path("outputs/prediction_result.csv")
METRICS_PATH = Path("outputs/model_metrics.csv")


st.set_page_config(page_title="Traffic Data Analysis", layout="wide")
st.title("城市交通运行数据分析与拥堵预测看板")


@st.cache_data
def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    读取看板展示需要的数据。
    """
    feature_df = pd.read_csv(FEATURE_PATH, parse_dates=["date_time"])
    prediction_df = pd.read_csv(PREDICTION_PATH, parse_dates=["date_time"])
    metrics_df = pd.read_csv(METRICS_PATH)
    return feature_df, prediction_df, metrics_df


if not FEATURE_PATH.exists() or not PREDICTION_PATH.exists() or not METRICS_PATH.exists():
    st.warning("请先运行：python src/main.py")
    st.stop()

feature_df, prediction_df, metrics_df = load_data()

col1, col2, col3, col4 = st.columns(4)
col1.metric("数据记录数", f"{len(feature_df):,}")
col2.metric("平均流量", f"{feature_df['traffic_volume'].mean():.0f}")
col3.metric("高风险占比", f"{(feature_df['risk_level'] == 'high').mean() * 100:.1f}%")
col4.metric("最佳模型 RMSE", f"{metrics_df.iloc[0]['rmse']:.1f}")

st.subheader("模型指标")
st.dataframe(metrics_df, use_container_width=True)

st.subheader("小时流量规律")
hourly_df = feature_df.groupby("hour", as_index=False)["traffic_volume"].mean()
st.line_chart(hourly_df, x="hour", y="traffic_volume")

st.subheader("预测结果对比")
plot_df = prediction_df.head(240).set_index("date_time")[
    ["target_next_hour_volume", "predicted_next_hour_volume"]
]
st.line_chart(plot_df)

st.subheader("拥堵风险等级分布")
risk_df = feature_df["risk_level"].value_counts().reset_index()
risk_df.columns = ["risk_level", "count"]
st.bar_chart(risk_df, x="risk_level", y="count")
