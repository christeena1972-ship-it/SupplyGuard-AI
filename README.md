
# SupplyGuard AI

## Explainable and Cost-Sensitive Machine Learning for Supply Chain Risk Prediction

**Author:** Christeena Joy  
**Module:** M516 Business Project in Big Data & AI

## Project Overview
SupplyGuard AI is a machine learning decision-support prototype designed to identify shipment-delay risk and support cost-sensitive supply chain decisions.

## Dataset
DataCo SMART Supply Chain Dataset, Mendeley Data, Version 5.

Source: https://data.mendeley.com/datasets/8gx2fvg2k6/5

- Original records: 180,519
- Unique orders: 65,752
- Historical late-risk rate: 54.82%

The raw dataset is excluded from this repository to protect customer personal information.

## Methodology
- Data cleaning and order-level aggregation
- Leakage-aware feature engineering
- Chronological training, validation and testing
- Logistic Regression
- Random Forest
- XGBoost
- SHAP and permutation importance
- Cost-sensitive threshold optimisation

## Main Results

| Metric | Result |
|---|---:|
| Selected model | XGBoost |
| Test accuracy | 71.88% |
| ROC-AUC | 0.7731 |
| F1-score | 0.6981 |
| Average precision | 0.8376 |
| Optimised threshold | 0.32 |
| Simulated cost reduction | 20.48% |

## Interactive Dashboard
The Streamlit application includes:

- Executive dashboard
- Order risk prediction
- Explainable AI
- Business cost analysis
- Model evaluation
- Project information

## How to Run
1. Download or clone this repository.
2. Create a data folder and place DataCoSupplyChainDataset.csv inside it.
3. Install the required Python dependencies.
4. Open SupplyGuard_Analysis (1).ipynb and run all cells to generate the model and analytical outputs.
5. Run the Streamlit application using:

    python -m streamlit run app.py

## Limitations
The system predicts historical recorded late-risk labels rather than independently verified delivery outcomes. Financial savings are simulated using hypothetical costs and intervention effectiveness.

This application is an academic research prototype, not a production-ready system.

## AI Assistance
Generative AI assisted with code development, troubleshooting and documentation. Notebook results and application demonstrations were generated through local execution.
