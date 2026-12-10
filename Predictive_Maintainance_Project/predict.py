import pandas as pd
import joblib


# ==========================================
# 1. LOAD SAVED MODEL AND PREPROCESSING
# ==========================================

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")


# ==========================================
# 2. GET INPUT FROM USER
# ==========================================

print("======================================")
print("     MACHINE FAILURE PREDICTION")
print("======================================")

machine_type = input("Enter machine type (L/M/H): ").upper()

air_temperature = float(
    input("Enter air temperature [K]: ")
)

process_temperature = float(
    input("Enter process temperature [K]: ")
)

rotational_speed = float(
    input("Enter rotational speed [rpm]: ")
)

torque = float(
    input("Enter torque [Nm]: ")
)

tool_wear = float(
    input("Enter tool wear [min]: ")
)


# ==========================================
# 3. ENCODE MACHINE TYPE
# ==========================================

machine_type_encoded = le.transform([machine_type])[0]


# ==========================================
# 4. CREATE INPUT DATA
# ==========================================

input_data = pd.DataFrame({
    "Type": [machine_type_encoded],
    "Air temperature [K]": [air_temperature],
    "Process temperature [K]": [process_temperature],
    "Rotational speed [rpm]": [rotational_speed],
    "Torque [Nm]": [torque],
    "Tool wear [min]": [tool_wear]
})


# ==========================================
# 5. STANDARDIZE INPUT
# ==========================================

input_scaled = scaler.transform(input_data)


# ==========================================
# 6. MAKE PREDICTION
# ==========================================

prediction = model.predict(input_scaled)[0]


# ==========================================
# 7. DISPLAY RESULT
# ==========================================

print("\n======================================")

if prediction == 1:
    print("WARNING: MACHINE FAILURE PREDICTED!")
else:
    print("Machine is unlikely to fail.")

print("======================================")