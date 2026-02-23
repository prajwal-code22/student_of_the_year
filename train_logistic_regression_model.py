import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import pickle

# Load dataset
df=pd.read_csv("student_of_year_5years.csv")
#features and target
X=df[["Academic", "ECA", "Leadership", "Discipline", "Dancing", "Singing", "Handwriting"]]
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

y=df["Target"]
model=LogisticRegression()
model.fit(X_scaled,y)
# Save the model using pickle
with open("scalar.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model trained and saved as model.pkl")