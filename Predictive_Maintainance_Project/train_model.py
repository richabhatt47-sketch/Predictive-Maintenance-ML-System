import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix


# ==========================================
# 1. LOAD THE DATASET
# ==========================================

df = pd.read_csv("data/ai4i2020.csv")

# show the first five rows of the dataset:
print("First 5 rows:")
print(df.head())


# ==========================================
# 2. CHECK DATASET
# ==========================================

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nMissing values:")
print(df.isnull().sum())


# ==========================================
# 3. ENCODE THE 'TYPE' COLUMN
# ==========================================

# Type contains L, M and H.
# Convert them into numbers.

le = LabelEncoder()

df["Type"] = le.fit_transform(df["Type"])


# ==========================================
# 4. DROP UNWANTED COLUMNS
# ==========================================

df = df.drop(columns=[
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
])


# ==========================================
# 5. CREATE INPUT FEATURES (X)
# ==========================================

X = df.drop(columns=["Machine failure"])


# ==========================================
# 6. CREATE TARGET VARIABLE (y)
# ==========================================

y = df["Machine failure"]


print("\nInput features (X):")
print(X.head())

print("\nTarget variable (y):")
print(y.head())


# ==========================================
# 7. CHECK X AND y SHAPE
# ==========================================

print("\nX shape:")
print(X.shape)

print("\ny shape:")
print(y.shape)


# ==========================================
# 8. SPLIT DATA INTO TRAINING AND TESTING
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Standardize the input features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nStandardization completed!")


print("\nTraining data shape:")
print(X_train.shape)

print("\nTesting data shape:")
print(X_test.shape)

print("\nTraining target shape:")
print(y_train.shape)

print("\nTesting target shape:")
print(y_test.shape)


# ==========================================
# 9. CREATE RANDOM FOREST MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# ==========================================
# 10. TRAIN THE MODEL
# ==========================================

model.fit(X_train, y_train)

print("\nModel training completed!")


# ==========================================
# 11. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

print("\nPredictions completed!")

print("\nFirst 20 predictions:")
print(y_pred[:20])


# ==========================================
# 12. CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ==========================================
# 13. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Plot confusion matrix
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Failure", "Failure"],
    yticklabels=["No Failure", "Failure"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Machine Failure Confusion Matrix")

plt.show()


# ==========================================
# 14. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Plot confusion matrix
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Failure", "Failure"],
    yticklabels=["No Failure", "Failure"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Machine Failure Confusion Matrix")

plt.show()


# ==========================================
# 15. SAVE THE MODEL AND PREPROCESSING
# ==========================================

joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")

print("\nModel saved successfully!")
print("Scaler saved successfully!")
print("Label encoder saved successfully!")