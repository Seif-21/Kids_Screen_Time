from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import json
from typing import List
import uvicorn

app = FastAPI(title="Kids Screen Time Predictor")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model, scaler, and feature names
model = joblib.load("final_classification_model.pkl")
scaler = joblib.load("scaler.pkl")
with open("feature_names.json", "r", encoding="utf-8") as f:
    FEATURES = json.load(f)

# Input schema
class InputData(BaseModel):
    Name: str
    Age: int
    Gender: str
    Primary_Device: str
    Location: str
    Educational_Hours: float
    Recreational_Hours: float
    Health_Impacts: List[str] = []

@app.post("/predict")
def predict(data: InputData):
    total_hours = data.Educational_Hours + data.Recreational_Hours
    recommended_max_hours = 5.0  

   
    has_health_issues = len(data.Health_Impacts) > 0


    ratio = data.Educational_Hours / data.Recreational_Hours if data.Recreational_Hours > 0 else data.Educational_Hours
    input_dict = {col: 0 for col in FEATURES}
    input_dict["Age"] = data.Age
    input_dict["Educational_to_Recreational_Ratio"] = ratio
    input_dict["High_Screen_Time"] = 1 if total_hours > recommended_max_hours else 0
    input_dict["Age_x_Ratio"] = data.Age * ratio


    gender_col = f"Gender_{data.Gender}"
    if gender_col in input_dict:
        input_dict[gender_col] = 1
    device_col = f"Primary_Device_{data.Primary_Device}"
    if device_col in input_dict:
        input_dict[device_col] = 1
    loc_col = f"Urban_or_Rural_{data.Location}"
    if loc_col in input_dict:
        input_dict[loc_col] = 1
    for impact in data.Health_Impacts:
        col_name = f"impact_{impact}"
        if col_name in input_dict:
            input_dict[col_name] = 1

   
    x_input = np.array([input_dict[col] for col in FEATURES]).reshape(1, -1)
    numeric_features = ["Age", "Educational_to_Recreational_Ratio", "High_Screen_Time", "Age_x_Ratio"]
    numeric_idx = [FEATURES.index(col) for col in numeric_features]
    x_input[:, numeric_idx] = scaler.transform(x_input[:, numeric_idx])

    # Prediction
    model_prediction = model.predict(x_input)[0]

    
    message = f"{data.Name} has spent {total_hours:.1f} hours on screens today. "

    if total_hours <= recommended_max_hours and not has_health_issues:
        message += "✅ The child is within allowed screen time!"
    elif has_health_issues and total_hours <= recommended_max_hours:
        message += "⚠️ Although the screen time is within allowed limits, the child shows health impacts. Consider reducing screen time 2 hours."
    else:
        message += "⚠️ The child exceeds recommended screen time! Reduce to 5 hours or less."
    
    return {
        "prediction": int(model_prediction),
        "total_hours": total_hours,
        "recommended_max_hours": recommended_max_hours,
        "message": message
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)
