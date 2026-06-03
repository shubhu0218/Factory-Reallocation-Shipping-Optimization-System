<img width="941" height="426" alt="image" src="https://github.com/user-attachments/assets/1e34030b-4cac-458b-8167-0a3d6b3588ad" />
<img width="950" height="485" alt="image" src="https://github.com/user-attachments/assets/149ceed5-2081-4a81-bece-0e12e885a661" />
<img width="955" height="488" alt="image" src="https://github.com/user-attachments/assets/a7701217-c157-4b81-a073-4e1b5297bdbc" />
<img width="955" height="495" alt="image" src="https://github.com/user-attachments/assets/03a206fb-b419-4127-8aa8-d83e3137a1d7" />
<img width="959" height="497" alt="image" src="https://github.com/user-attachments/assets/d90e9de8-1317-4d9d-8c51-d554b8172388" />
<img width="959" height="497" alt="Nassau Candy Distributor" src="https://github.com/user-attachments/assets/795f0c6c-f4cb-4283-bc39-1da8a9e2d9a8" />
# Nassau Candy Factory Reallocation & Shipping Optimization Recommendation System

An industry-grade logistics control tower, predictive delay engine, and multi-criteria optimization system built for **Nassau Candy Distributor**. 

This system uses machine learning to predict delivery lead times, simulates product reallocations across 5 North American factories, and identifies optimal shipping configurations to reduce delays and maximize profitability.

---

## 📂 Project Structure

```
Factory_Optimization_Project/
│
├── data/
│   ├── generate_dataset.py           # Synthetic dataset generator (~10,195 B2B rows)
│   └── nassau_candy_logistics.csv     # Raw generated dataset
│
├── src/
│   ├── utils.py                       # Factory/State coordinates mapping
│   ├── preprocessing.py               # Missing values, outliers, encoding, scaling
│   ├── feature_engineering.py         # Derives lead times, geodesic distances, risk ratings
│   ├── modeling.py                    # Regressor pipelines (LR, Random Forest, Gradient Boosting)
│   ├── optimization.py                # Weighted multi-attribute score calculations
│   ├── simulation.py                  # Simulation engine for reallocations
│   ├── clustering.py                  # KMeans logistics clustering
│   └── run_pipeline.py                # Complete end-to-end ML & clustering run script
│
├── dashboard/
│   ├── app.py                         # Landing page: Executive Overview
│   ├── pages/
│   │   ├── 1_Factory_Simulator.py     # Real-time simulation and priority weighting
│   │   ├── 2_What_If_Analysis.py      # Volume stress tests and distrib box plots
│   │   ├── 3_Recommendations.py       # Ranked portfolio-wide recommendations grid
│   │   ├── 4_Risk_Panel.py            # Vulnerability alerting and concern logs
│   │   └── 5_Clustering_Analysis.py   # 3D spatial KMeans clustering plots
│   └── assets/
│       └── custom.css                 # Advanced styling sheets
│
├── models/                            # Serialized model pipelines (.joblib)
├── outputs/                           # Diagnostic matrices and importances
├── requirements.txt                   # Standard package dependencies
└── research_report.md                 # Academic/Corporate research paper
```

---

## ⚡ Quick Start Instructions

Follow these steps in your terminal inside the project directory:

### 1. Set Up Environment & Install Dependencies
Ensure you have Python 3.8+ installed, then install the package requirements:
```bash
pip install -r requirements.txt
```

### 2. Generate the Dataset
Create the synthetic Nassau Candy dataset of 10,195 records:
```bash
python data/generate_dataset.py
```
This saves the dataset to `data/nassau_candy_logistics.csv`.

### 3. Run the Machine Learning Pipeline
Train the regressor models (Linear Regression, Random Forest, and Gradient Boosting), select the best model, run unsupervised clustering, and enrich the dataset:
```bash
python src/run_pipeline.py
```
This script will:
* Remove shipping outliers from the training set.
* Train, compare, and select the best model (typically Gradient Boosting or Random Forest).
* Save the winning pipeline to `models/best_model.joblib`.
* Run KMeans clustering on shipping routes.
* Export the enriched dataset to `data/nassau_candy_logistics_enriched.csv` for high-speed dashboard rendering.

### 4. Run the Streamlit Dashboard
Launch the multi-page Streamlit application:
```bash
streamlit run dashboard/app.py
```
Open the local URL displayed (e.g., `http://localhost:8501`) in your browser to interact with the system.

---

## 🎨 Dashboard Highlights

1. **Executive Overview**: High-level metric cards, interactive map overlaying factory stars and customer sales bubbles, correlation charts, and key bulleted findings.
2. **Factory Simulator**: Direct dropdown product selector, sliding priority weights (Speed, Profit, Risk), current vs alternative comparisons, and tradeoff scatter charts.
3. **What-If Scenario Analysis**: Side-by-side factory box plots showing shipping distributions under normal and high stress loads (1x - 3x holiday demand scaling).
4. **Recommendation Dashboard**: Ranked portfolio reallocations highlighting top day-savings opportunities, and a simulated "Apply Reallocations" impact button.
5. **Risk & Impact Panel**: System warning logs showing margin compressions, same-day delivery risks, and high-risk customer zones.
6. **Clustering Analysis**: Interactive 3D spatial plot of distance vs lead time vs profit margin, labeled by KMeans route profiles.
