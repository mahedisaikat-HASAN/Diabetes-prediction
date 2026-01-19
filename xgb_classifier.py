# required module
import numpy as np
import pandas as pd
import pickle
#sklearn
from sklearn.model_selection import train_test_split,RandomizedSearchCV,cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,recall_score,precision_score

#data loading and shape
df=pd.read_csv(r"diabetes.csv")
df.head(5)
# data splitted into feature and taget
x=df.drop(columns="Outcome",axis=1)
y=df["Outcome"]
#outlier detection
#use IQR METHOD on Insulin for outlier detection [in box plot, identfied that insulin feature may have higher oulier ]
col="Insulin"
q1=x[col].quantile(0.25)
q3=x[col].quantile(0.75)
IQR=q3-q1
lower=q1-1.5*IQR
upper=q3+1.5*IQR
outlier=x[(x[col]<lower) | (x[col]>upper)]
print(f"number of detected outlier in {col}: {len(outlier)}")
# use cap outliers( winsorization like approach) to replace outlier using lower and upper value 
x_capped=x.copy()
x_capped[col]=x[col].clip(lower,upper) # it replace data which are lower than lower using lower and similar to upper

#train test splitting
x_train,x_test,y_train,y_test=train_test_split(x_capped,y,test_size=0.2,random_state=42,stratify=y)
#pipline
pipe_xgb = Pipeline(
      [
          ('scaller',StandardScaler()),
          ('model',XGBClassifier(n_estimators=109,
                    max_depth=2,
                    learning_rate=0.2,
                    subsample=0.5,
                    colsample_bytree=0.8,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42))
      ]
  )
#training
pipe_xgb.fit(x_train,y_train)
#prediction
y_pred=pipe_xgb.predict(x_test)
#evaluation
print("accuracy: ",accuracy_score(y_test,y_pred))
print("classification report: \n",classification_report(y_test,y_pred))
print("confusion matrix: ",confusion_matrix(y_test,y_pred))

#model saving
with open("diabetes_predictor_pipe.pkl","wb") as file:
  pickle.dump(pipe_xgb,file)
