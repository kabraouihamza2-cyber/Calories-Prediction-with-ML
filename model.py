import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
import matplotlib.pyplot as plt
import joblib 

pd.set_option('display.max_columns', None)
df=pd.read_csv("caloriesData.csv")
#watching informations about dataset(columns numbre ,columns types)
#df.info()
#linges&columns numbers
#print(df.shape)
#watching informations about first 5 lignes
#print(df.head())
#watching informations about last 5 lignes
#print(df.tail())

#DATA CLEANING 
#MISSING VALUE
#print(df.isna().sum()) #Missing values by colums
#print(df.isna().mean()*100) #AVG MV by columns
df=df.dropna(subset=["Calories"]) #Delete the NAN VALUES 
#print(df.isna().sum())
#print(df["Calories"])
#for i, valeur in enumerate(df["Calories"]):
#    print(f"{i},{valeur}")

#Dupplicated Value
#print(df.duplicated().sum()) 7 dupplicated value
#print(df[df.duplicated(keep=False)]) #Watching dupplicated lignes with the first 
df=df.drop_duplicates() #Delete dupplicated value
#print(df.duplicated().sum())

#Fixing types
#print(df.dtypes) #Types already correct

#Outliers
#print(df.describe())
lower = df["Duration"].quantile(0.01)
upper = df["Duration"].quantile(0.99) 
df["Duration"] = df["Duration"].clip(lower, upper)
#print(df.describe()) 



#Feature engineering
# BINING 
df["Intensity"] = df["Pulse"] / df["Maxpulse"] #Create new columns Intensity 
#print(df["Intensity"])

#Encoding Not necessairie because we have jast numerique values

#Split (Divise the data in 2 parts : Parte of train , part of Test)
X=pd.concat([df[["Duration"]],
  df[["Pulse"]],
  df[["Maxpulse"]],
  df[["Intensity"]]
],axis=1)
Y=df["Calories"]
X_Train,X_Test,Y_Train,Y_Test=train_test_split(
  X , # All features(Duration,Pulse,MaxPulse)
  Y , # Target (Calories)
  test_size=0.2 , # avg Data for Test  :20% , for Training:80% 
  random_state=42 , # The same split in any execution(méme distribution aléatoire des données à chaque split)
  #stratify=Y    # Keep the same proportion of  
)
#print({X_Train.shape})

#Scaling : Make the values in the same scale
scaler=StandardScaler()
X_train_Scaler=scaler.fit_transform(X_Train)
X_Test_Scaler=scaler.transform(X_Test)

#Organise the data training in new dataframe
X_train_Scaler_df=pd.DataFrame(X_train_Scaler,columns=X_Train.columns)
X_test_Scaler_df  = pd.DataFrame(X_Test_Scaler,  columns=X_Test.columns)
#print(X_train_Scaler_df.info())
#print(X_train_Scaler_df)

#Feaure selection
#corr = df.corr()
#sns.heatmap(corr, annot=True, cmap="coolwarm")
#plt.show()


# Étape 1 — Create Model
model = RandomForestRegressor(n_estimators=100, random_state=42)

# Étape 2 —Training
model.fit(X_train_Scaler, Y_Train)

# Étape 3 — Prédict
y_pred = model.predict(X_Test_Scaler)

# Étape 4 — Évaluation
mae  = mean_absolute_error(Y_Test, y_pred)
mse  = mean_squared_error(Y_Test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(Y_Test, y_pred)

print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.2f}")

# Save  modèle and scaler
joblib.dump(model,  "model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("model.pkl  saved")
print("scaler.pkl saved")

# Étape 5 — reel visualisation vs Prédit
plt.figure(figsize=(8,6))
plt.scatter(Y_Test, y_pred, color="blue", alpha=0.5)
plt.plot([Y_Test.min(), Y_Test.max()],
[Y_Test.min(), Y_Test.max()],
color="red", linewidth=2)
plt.xlabel("Valeurs Réelles")
plt.ylabel("Valeurs Prédites")
plt.title("Réel vs Prédit — Random Forest")
plt.show()

# Étape 6 — Feature importance
importances = pd.Series(model.feature_importances_, index=X_Train.columns)
importances.sort_values().plot(kind="barh", color="steelblue")
plt.title("Importance des Features")
plt.xlabel("Score d'importance")
plt.show()

