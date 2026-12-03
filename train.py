import numpy as np
from sklearn.linear_model import LinearRegression
import joblib
import os

# Training data
# X = Study hours
# y = Student marks

X = np.array([
    [1],[2],[3],[4],[5],[6],[7],[8]
])

y = np.array([20, 30, 40, 50, 60, 70, 80, 90])

# Create ML model
model = LinearRegression()

# Train Model
model.fit(X,y)

# Create model directory
os.makedirs("model", exist_ok=True)

# Save trained model
joblib.dump(model, "model/student_model.pkl")

print("Machine Learning Model Trained Successfully")

# Test prediction
prediction = model.predict([[5]])

print("Predicted marks for 5 study hours:", prediction[0])