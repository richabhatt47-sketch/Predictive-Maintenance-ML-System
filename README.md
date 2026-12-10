# ⚙️ Predictive Maintenance ML System

An end-to-end Machine Learning web application built with *Python, **Scikit-Learn, and **Streamlit* to predict industrial machine failure using real-time sensor readings.

## 🚀 Key Features
- *Data Preprocessing:* Handled categorical encoding (LabelEncoder), removed non-predictive ID columns (UDI, Product ID) to prevent noise, and standardized sensor scales (StandardScaler).
- *Model Training:* Trained a RandomForestClassifier (100 estimators) on the AI4I 2020 Predictive Maintenance dataset.
- *Interactive Dashboard:* Built a clean web interface using *Streamlit* to input air temperature, process temperature, rotational speed, torque, and tool wear to check failure risk.

## 🛠️ Tech Stack
- *Language:* Python
- *Libraries:* Pandas, Scikit-Learn, Joblib, Streamlit

## 💻 How to Run Locally
1. Clone this repository and open the Predictive_Maintainance_Project folder.
2. Install dependencies: pip install -r requirements.txt
3. Run the Streamlit app: streamlit run app.py