from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


IMAGE_DIR = Path("images")
WIDTH = 1100
HEIGHT = 560
MARGIN_LEFT = 90
MARGIN_RIGHT = 40
MARGIN_TOP = 70
MARGIN_BOTTOM = 80


def _font(size: int) -> ImageFont.ImageFont:
    """
    获取绘图字体，环境没有指定字体时使用默认字体。
    """
    try:
        return ImageFont.truetype("Arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _new_canvas(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """
    创建基础画布并绘制标题和坐标轴。
    """
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    draw.text((MARGIN_LEFT, 25), title, fill="#1f2937", font=_font(24))
    draw.line((MARGIN_LEFT, HEIGHT - MARGIN_BOTTOM, WIDTH - MARGIN_RIGHT, HEIGHT - MARGIN_BOTTOM), fill="#6b7280", width=2)
    draw.line((MARGIN_LEFT, MARGIN_TOP, MARGIN_LEFT, HEIGHT - MARGIN_BOTTOM), fill="#6b7280", width=2)
    return image, draw


def _scale_points(values: list, min_value: Optional[float] = None, max_value: Optional[float] = None) -> list:
    """
    将一组数值映射到画布坐标。
    """
    if len(values) == 1:
        values = values + values
    min_value = min(values) if min_value is None else min_value
    max_value = max(values) if max_value is None else max_value
    value_range = max(max_value - min_value, 1)
    chart_width = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    chart_height = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM

    points = []
    for index, value in enumerate(values):
        x = MARGIN_LEFT + int(index * chart_width / max(len(values) - 1, 1))
        y = HEIGHT - MARGIN_BOTTOM - int((value - min_value) * chart_height / value_range)
        points.append((x, y))
    return points


def _draw_line_chart(title: str, series_map: dict[str, list[float]], output_path: Path) -> None:
    """
    绘制简单折线图。
    """
    image, draw = _new_canvas(title)
    colors = ["#2563eb", "#dc2626", "#059669", "#7c3aed"]

    clean_series_map = {
        label: [float(value) for value in values if pd.notna(value)]
        for label, values in series_map.items()
    }
    all_values = [value for values in clean_series_map.values() for value in values]
    min_value = min(all_values)
    max_value = max(all_values)
    value_range = max(max_value - min_value, 1)
    chart_width = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    chart_height = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM

    for tick in range(5):
        y = MARGIN_TOP + int(tick * chart_height / 4)
        value = max_value - tick * value_range / 4
        draw.line((MARGIN_LEFT, y, WIDTH - MARGIN_RIGHT, y), fill="#e5e7eb")
        draw.text((20, y - 8), f"{value:.0f}", fill="#4b5563", font=_font(12))

    for idx, (label, values) in enumerate(clean_series_map.items()):
        points = _scale_points(values, min_value=min_value, max_value=max_value)
        color = colors[idx % len(colors)]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for point in points[:: max(1, len(points) // 24)]:
            draw.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=color)
        legend_x = MARGIN_LEFT + idx * 180
        draw.rectangle((legend_x, HEIGHT - 35, legend_x + 18, HEIGHT - 20), fill=color)
        draw.text((legend_x + 24, HEIGHT - 38), label, fill="#111827", font=_font(14))

    draw.text((WIDTH - MARGIN_RIGHT - 95, HEIGHT - MARGIN_BOTTOM + 25), "time/order", fill="#4b5563", font=_font(12))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _draw_bar_chart(title: str, labels: list[str], values: list[float], output_path: Path) -> None:
    """
    绘制简单柱状图。
    """
    image, draw = _new_canvas(title)
    max_value = max(values) if values else 1
    chart_width = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    chart_height = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
    bar_gap = 24
    bar_width = max(30, int((chart_width - bar_gap * (len(values) + 1)) / max(len(values), 1)))
    colors = ["#2563eb", "#059669", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2", "#4b5563"]

    for tick in range(5):
        y = MARGIN_TOP + int(tick * chart_height / 4)
        value = max_value - tick * max_value / 4
        draw.line((MARGIN_LEFT, y, WIDTH - MARGIN_RIGHT, y), fill="#e5e7eb")
        draw.text((20, y - 8), f"{value:.0f}", fill="#4b5563", font=_font(12))

    for index, (label, value) in enumerate(zip(labels, values)):
        x0 = MARGIN_LEFT + bar_gap + index * (bar_width + bar_gap)
        x1 = x0 + bar_width
        y0 = HEIGHT - MARGIN_BOTTOM - int(value * chart_height / max_value)
        y1 = HEIGHT - MARGIN_BOTTOM
        draw.rectangle((x0, y0, x1, y1), fill=colors[index % len(colors)])
        draw.text((x0, y0 - 18), f"{value:.0f}", fill="#111827", font=_font(12))
        draw.text((x0, y1 + 12), str(label)[:12], fill="#4b5563", font=_font(12))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def plot_flow_trend(feature_df: pd.DataFrame) -> None:
    """
    绘制月度平均交通流量趋势图。
    """
    monthly_df = feature_df.set_index("date_time")["traffic_volume"].resample("ME").mean().dropna()
    _draw_line_chart("Monthly Average Traffic Volume", {"traffic_volume": monthly_df.tolist()}, IMAGE_DIR / "flow_trend.png")


def plot_peak_compare(feature_df: pd.DataFrame) -> None:
    """
    绘制工作日和周末的小时流量对比图。
    """
    hourly_df = feature_df.groupby(["hour", "is_weekend"])["traffic_volume"].mean().unstack()
    _draw_line_chart(
        "Hourly Traffic Pattern: Weekday vs Weekend",
        {
            "Weekday": hourly_df.get(0, pd.Series(dtype=float)).tolist(),
            "Weekend": hourly_df.get(1, pd.Series(dtype=float)).tolist(),
        },
        IMAGE_DIR / "peak_compare.png",
    )


def plot_weather_impact(feature_df: pd.DataFrame) -> None:
    """
    绘制不同天气条件下的平均交通流量。
    """
    weather_df = (
        feature_df.groupby("weather_main")["traffic_volume"]
        .mean()
        .sort_values(ascending=False)
        .head(8)
    )
    _draw_bar_chart("Average Traffic Volume by Weather", weather_df.index.tolist(), weather_df.tolist(), IMAGE_DIR / "weather_impact.png")


def plot_prediction_result(prediction_df: pd.DataFrame) -> None:
    """
    绘制预测值和真实值对比图。
    """
    sample_df = prediction_df.head(240).copy()
    _draw_line_chart(
        "Next Hour Traffic Volume Prediction",
        {
            "Actual": sample_df["target_next_hour_volume"].tolist(),
            "Predicted": sample_df["predicted_next_hour_volume"].tolist(),
        },
        IMAGE_DIR / "prediction_result.png",
    )


def plot_risk_level(feature_df: pd.DataFrame) -> None:
    """
    绘制拥堵风险等级分布图。
    """
    risk_order = ["low", "medium", "high"]
    risk_df = feature_df["risk_level"].value_counts().reindex(risk_order)
    _draw_bar_chart("Traffic Congestion Risk Level Distribution", risk_order, risk_df.fillna(0).tolist(), IMAGE_DIR / "risk_level.png")


def generate_all_plots(feature_df: pd.DataFrame, prediction_df: pd.DataFrame) -> None:
    """
    生成项目展示所需的全部图表。
    """
    feature_df = feature_df.copy()
    prediction_df = prediction_df.copy()
    feature_df["date_time"] = pd.to_datetime(feature_df["date_time"])
    prediction_df["date_time"] = pd.to_datetime(prediction_df["date_time"])

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    plot_flow_trend(feature_df)
    plot_peak_compare(feature_df)
    plot_weather_impact(feature_df)
    plot_prediction_result(prediction_df)
    plot_risk_level(feature_df)
    print(f"图表已生成：{IMAGE_DIR}")
