from fastapi import FastAPI
from pydantic import BaseModel
import pickle

app = FastAPI(title="Spam Classifier")

# Load model and vectorizer at startup
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

class EmailRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(request: EmailRequest):
    features = vectorizer.transform([request.text])
    prediction = model.predict(features)[0]
    result = "🚨 SPAM" if prediction == 1 else "✅ NOT SPAM"
    return {"result": result}