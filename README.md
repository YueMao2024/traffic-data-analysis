# Traffic Data Analysis

中文项目名：城市交通运行数据分析与拥堵预测项目

## 项目简介

本项目基于公开交通流量数据，使用 Python 完成数据读取、数据清洗、特征构建、趋势分析、可视化展示和交通流量预测建模。项目目标是识别交通运行的时间规律、早晚高峰特征、工作日与周末差异、天气影响和潜在拥堵风险，并进一步形成面向智慧交通场景的解决方案原型。

## 数据来源

数据集：Metro Interstate Traffic Volume Dataset  
来源：UCI Machine Learning Repository  
本项目已将原始数据下载到 `data/raw/Metro_Interstate_Traffic_Volume.csv.gz`。

该数据包含小时级交通流量、天气、温度、雨雪、云量、节假日和时间字段，适合作为智慧交通时序分析与预测的 MVP 数据。

## 项目结构

```text
traffic-data-analysis/
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── load_data.py
│   ├── clean_data.py
│   ├── feature_build.py
│   ├── train_model.py
│   ├── plot_result.py
│   └── main.py
├── reports/
│   ├── project_summary.md
│   └── solution_note.md
├── images/
└── outputs/
```

## 技术工具

- Python
- Pandas / NumPy
- Pillow
- Scikit-learn
- Streamlit

## 运行方式

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/main.py
streamlit run app.py
```

本地已创建 `.venv`，也可以直接运行：

```bash
.venv/bin/python src/main.py
.venv/bin/streamlit run app.py
```

## 已实现功能

- 原始交通数据读取与清洗；
- 构建小时、星期、月份、工作日/周末、节假日、早晚高峰等特征；
- 构建滞后流量和滚动均值特征，用于下一小时流量预测；
- 使用上一小时流量朴素基线和随机森林进行模型对比；
- 输出 MAE、RMSE、R2 等模型指标；
- 生成交通趋势、早晚高峰、天气影响、预测结果和拥堵风险等级图；
- 提供 Streamlit 简易看板；
- 输出面向运营商解决方案工程师岗位的项目总结和方案说明。

## 结果展示

### 月度交通流量趋势

![flow trend](images/flow_trend.png)

### 工作日与周末小时流量对比

![peak compare](images/peak_compare.png)

### 下一小时流量预测结果

![prediction result](images/prediction_result.png)

### 拥堵风险等级分布

![risk level](images/risk_level.png)

## 项目亮点

- 将高维时序数据处理能力迁移到智慧交通业务场景；
- 形成从数据治理、指标构建、AI 预测到可视化展示的完整闭环；
- 不只关注模型效果，也关注行业表达和解决方案包装；
- 可扩展到智慧城市、重点区域交通保障、智慧园区和大型活动客流车流预测等场景。

## 和运营商能力的结合

- 云：使用云平台承载数据处理、模型训练和可视化服务；
- 网：通过 5G/5G-A、物联网、视频监控、车路协同设备采集交通数据；
- 数：对交通流量、天气、节假日、区域客流等数据进行治理和指标构建；
- 智：使用机器学习模型预测交通流量和拥堵风险；
- 安：对位置数据和交通运行数据进行脱敏、权限控制和安全管理。
