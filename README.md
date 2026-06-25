# Automotive Vehicle Engine Health Prediction

A machine learning project that predicts whether a vehicle's engine is **healthy or faulty** using real-time sensor readings such as engine RPM, oil pressure, fuel pressure, coolant pressure, oil temperature, and coolant temperature.

## 📌 Overview

This project performs exploratory data analysis (EDA) on engine sensor data and trains/compares multiple classification models to predict `Engine Condition` (1 = Healthy, 0 = Faulty):

- Logistic Regression
- Support Vector Machine (SVM)
- Naive Bayes
- Random Forest (with GridSearchCV hyperparameter tuning)
- XGBoost (with GridSearchCV hyperparameter tuning)

## 📊 Dataset

`engine_data.csv` contains **19,535 rows** with the following columns:

| Column | Description |
|---|---|
| Engine rpm | Engine rotational speed |
| Lub oil pressure | Lubricating oil pressure |
| Fuel pressure | Fuel system pressure |
| Coolant pressure | Coolant system pressure |
| lub oil temp | Lubricating oil temperature |
| Coolant temp | Coolant temperature |
| Engine Condition | Target label — 1 (Healthy) / 0 (Faulty) |

## 📈 Results

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.6619 |
| SVM | 0.6424 |
| Naive Bayes | 0.6511 |
| Random Forest | 0.6598 |
| Random Forest (tuned) | 0.6598 |
| XGBoost (tuned) | **0.6643** |

XGBoost (after hyperparameter tuning) gave the best performance among the tested models.

## 🗂️ Project Structure

```
engine-health-prediction/
├── Automotive_Vehicles_Engine_Health.ipynb   # Main notebook (EDA + model training)
├── engine_data.csv                           # Dataset
├── requirements.txt                          # Python dependencies
└── README.md                                 # Project documentation
```

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

## ▶️ Running the Project

1. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
2. Open `Automotive_Vehicles_Engine_Health.ipynb`.
3. **Important:** This notebook was originally written for Google Colab, so it loads the CSV from a Google Drive path. Before running locally, update the data-loading cell from:
   ```python
   df = pd.read_csv("/content/drive/MyDrive/BIA Data Science/Project/engine_data.csv")
   ```
   to:
   ```python
   df = pd.read_csv("engine_data.csv")
   ```
   (assuming `engine_data.csv` is in the same folder as the notebook).
4. Run all cells from top to bottom (`Cell` → `Run All`, or run sequentially with `Shift + Enter`).

## 🛠️ Tech Stack

- Python 3
- pandas, numpy — data handling
- matplotlib, seaborn — visualization
- scikit-learn — ML models, train/test split, GridSearchCV, metrics
- xgboost — gradient boosting classifier

## 🚀 Future Improvements

- Try additional models (LightGBM, neural networks)
- Address class imbalance / feature scaling more rigorously
- Deploy the best model as a simple web app (Flask/Streamlit) for live predictions
- Add cross-validation reporting for all models, not just RF/XGBoost

## 📄 License

This project is open-source. Feel free to use and modify it (consider adding an MIT License file if you want to make this explicit on GitHub).
