from pathlib import Path

from clean_data import clean_traffic_data, save_cleaned_data
from feature_build import build_features
from load_data import load_raw_data
from plot_result import generate_all_plots
from train_model import save_model_outputs, train_and_evaluate


FEATURE_DATA_PATH = Path("data/processed/traffic_features.csv")


def main() -> None:
    """
    项目主流程：读取数据、清洗数据、构建特征、训练模型、生成图表。
    """
    raw_df = load_raw_data()
    cleaned_df = clean_traffic_data(raw_df)
    save_cleaned_data(cleaned_df)

    feature_df = build_features(cleaned_df)
    FEATURE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(FEATURE_DATA_PATH, index=False)
    print(f"特征数据已保存：{FEATURE_DATA_PATH}")

    model, metrics_df, prediction_df = train_and_evaluate(feature_df)
    save_model_outputs(model, metrics_df, prediction_df)

    generate_all_plots(feature_df, prediction_df)
    print("智慧交通数据分析与预测流程运行完成。")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
