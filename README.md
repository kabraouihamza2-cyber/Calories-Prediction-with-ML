#  Calories Prediction App

Prediction burned calories with Machine Learning.

##  Description
This project predicts calories burned based on
duration, pulse and maximum pulse
of physical exercise.

## Dataset
Dataset used is extract from Kaggle :
https://www.kaggle.com/datasets/...

Download the file and rename it :
caloriesData.csv

## Technologies
Python (Main Languge)
Scikit-learn (Model ML , split , scaling , evaluation)
Flask (Api Rest)
Bootstrap(Frontend)
Matplotlib/Seaborne (generate plots , Data visualization)
Pandas/Numpy(Data manipulation & statistique methodes)
Joblib(Saving model)
## Modele
Random Forest Regressor · R² = 0.86

## Generet the modele
Lancer pipeline.py pour générer model.pkl et scaler.pkl :
python pipeline.py

## Installation
pip install -r requirements.txt
python appFlask.py

## Utilisation(Browser)
Ouvrir http://127.0.0.1:5000