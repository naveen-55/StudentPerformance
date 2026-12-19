import joblib

def load_model():
    return joblib.load("saved_model/spas_model.pkl")
