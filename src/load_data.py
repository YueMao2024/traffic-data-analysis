from pathlib import Path
from typing import Union

import pandas as pd


RAW_DATA_PATH = Path("data/raw/Metro_Interstate_Traffic_Volume.csv.gz")


def load_raw_data(file_path: Union[str, Path] = RAW_DATA_PATH) -> pd.DataFrame:
    """
    读取原始交通数据。

    参数：
        file_path: 原始数据文件路径，支持 csv 或 csv.gz
    返回：
        df: 原始数据表
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"未找到数据文件：{file_path}")

    df = pd.read_csv(file_path)
    print(f"原始数据读取完成：{df.shape[0]} 行，{df.shape[1]} 列")
    return df


if __name__ == "__main__":
    load_raw_data()
