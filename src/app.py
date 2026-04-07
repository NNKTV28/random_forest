import pickle
import pandas as pd

MODEL_PATH = "../models/random_forest_diabetes.pkl"


def loadModel(modelPath=MODEL_PATH):
    with open(modelPath, "rb") as file:
        modelPackage = pickle.load(file)
    return modelPackage


def predictDiabetes(patientData, modelPackage):
    model = modelPackage["model"]
    featureNames = modelPackage["featureNames"]

    if isinstance(patientData, dict):
        patientData = pd.DataFrame([patientData])

    patientData = patientData[featureNames]
    prediction = model.predict(patientData)
    probability = model.predict_proba(patientData)[:, 1]

    return prediction[0], probability[0]


if __name__ == "__main__":
    modelPackage = loadModel()
    print(f"Model: Random Forest Classifier")
    print(f"Best params: {modelPackage['bestParameters']}")
    print(f"Test Accuracy: {modelPackage['testAccuracy']:.4f}")
    print(f"Test F1:       {modelPackage['testF1']:.4f}")
    print(f"Test AUC-ROC:  {modelPackage['testAucRoc']:.4f}")

    samplePatient = {
        "Pregnancies": 6,
        "Glucose": 148,
        "BloodPressure": 72,
        "SkinThickness": 35,
        "Insulin": 125,
        "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.627,
        "Age": 50
    }

    prediction, probability = predictDiabetes(samplePatient, modelPackage)
    result = "Diabetes" if prediction == 1 else "No Diabetes"
    print(f"\nSample prediction: {result} (probability: {probability:.3f})")
