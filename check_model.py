
import pickle

with open("models/delay_model.pkl", "rb") as file:
    model = pickle.load(file)

print("Model Type:", type(model))
print("Model Details:", model)
