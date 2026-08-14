import joblib 

def load_model():

    model = joblib.load('C:/Users/nader/Desktop/project/models/XGB_diabetes.pkl')

    return model

model = load_model()
print(model)