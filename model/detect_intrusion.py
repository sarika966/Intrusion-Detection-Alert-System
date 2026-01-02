import pickle
import pandas as pd
from alert import send_alert

# Load trained model
with open("ids_model.pkl", "rb") as f:
    model = pickle.load(f)

# FIX: Capitalize the keys to match your dataset headers
incoming_data = pd.DataFrame([{
    "Duration": 0,
    "Protocol": 1,
    "Src_Bytes": 450,
    "Dst_Bytes": 0
}])

# Prediction
prediction = model.predict(incoming_data)

if prediction[0] == 1:
    send_alert()
else:
    print("✅ Normal Network Activity")