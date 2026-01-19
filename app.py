import gradio as gr
import pickle
import pandas as pd
import numpy as np

#load pickle file
with open("diabetes_predictor_pipe.pkl","rb") as file:
    model=pickle.load(file)

def predict_daiabetes(Pregnancies, Glucose, BloodPressure, SkinThickness,Insulin,
       BMI, DiabetesPedigreeFunction, Age):
    input_df=pd.DataFrame([[Pregnancies, Glucose, BloodPressure, SkinThickness,Insulin,
       BMI, DiabetesPedigreeFunction, Age]],columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
       'BMI', 'DiabetesPedigreeFunction', 'Age'])
    prediction=model.predict(input_df)[0]
    return f" prediction of Diabetes(Yes/No): {"yes" if prediction==1 else "No"}"

inputs=[gr.Slider(0,17,step=1,label="Pregnancies"),
    gr.Number(label="Glucose",value=120),
    gr.Number(label="BloodPressure",value=122),
    gr.Number(label="SkinThickness",value=20),
    gr.Number(label="Insulin"),
    gr.Number(label="BMI",value=32),
    gr.Number(label="DiabetesPedigreeFunction",value=0.47),
    gr.Slider(1, 90, step=1, label="Age")]
    

app=gr.Interface(
    fn=predict_daiabetes,
    inputs=inputs,
    outputs="text",
    title="Diabetes Prediction"

)

app.launch()