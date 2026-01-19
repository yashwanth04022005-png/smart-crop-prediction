import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("data_core.csv")

# Encode Soil Type
soil_encoder = LabelEncoder()
data['Soil Type'] = soil_encoder.fit_transform(data['Soil Type'])

# Encode Crop Type (TARGET)
crop_encoder = LabelEncoder()
data['Crop Type'] = crop_encoder.fit_transform(data['Crop Type'])

# Features & Target
X = data[['Temparature', 'Humidity', 'Moisture',
          'Soil Type', 'Nitrogen', 'Phosphorous', 'Potassium']]
y = data['Crop Type']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Save model & encoders
joblib.dump(model, "crop_model.pkl")
joblib.dump(soil_encoder, "soil_encoder.pkl")
joblib.dump(crop_encoder, "crop_encoder.pkl")

print("Model & encoders saved successfully")
