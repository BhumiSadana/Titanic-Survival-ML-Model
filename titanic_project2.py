import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import pickle
import streamlit as st
from streamlit_option_menu import option_menu

#load
df=pd.read_csv("titanic.csv")
print(df.head(5))

#preprocessing
print(df.isnull().sum())

print(df.dtypes)

df["Age"].fillna(df["Age"].mean(),inplace=True)
df["Cabin"].fillna("None",inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0],inplace=True)

num_feature=['Fare','Age','Parch','SibSp']
cat_feature=['Cabin','Embarked','Sex']

X=df[num_feature+cat_feature]
y=df["Survived"]

preprocessor=ColumnTransformer([
    ('num',StandardScaler(),num_feature),
    ('cat',OneHotEncoder(handle_unknown="ignore"),cat_feature)
    ])

pipeline=Pipeline([
    ('preprocessor',preprocessor),
    ('classifier',RandomForestClassifier(random_state=42))
    ])


params_dist={
    'classifier__n_estimators':[50,100,200],
    'classifier__max_depth':[5,10,None],
    'classifier__min_samples_split':[2,5]
     
    }


grid=GridSearchCV(pipeline,params_dist,cv=5,scoring='accuracy')

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y,)


grid.fit(X_train,y_train)

y_pred=grid.predict(X_test)

print("Accruracy:",accuracy_score(y_test,y_pred))
print("Confusion Matrix:",confusion_matrix(y_test,y_pred))
print('Classification_report:',classification_report(y_test,y_pred))


#feature
importance=grid.best_estimator_.named_steps['classifier'].feature_importances_
feature_names=grid.best_estimator_.named_steps['preprocessor'].get_feature_names_out()


with st.sidebar:
    selected=option_menu('Titanic Survival System',['Survival Prediction'],icons=['activity'],default_index=0)


if(selected=='Survival Prediction'):
    st.title('Titanic Survival Prediction Using ML')
    col1,col2,col3=st.columns(3)
    with col1:
        Age=st.number_input("Enter Age",min_value=0,max_value=100,value=30)
    with col2:
        Parch=st.number_input("Enter Parch",min_value=0,max_value=10,value=0)
    with col3:
        Fare=st.number_input('Enter Fare',min_value=0,max_value=500,value=50)
    with col1:
        Sex=st.selectbox("Sex",["male","female"])
    with col2:
        Embarked=st.selectbox("Embarked",["C","Q","S"])
    with col3:
        SibSp=st.number_input('Enter Sibsp',min_value=0,max_value=10,value=0)
    with col1:
        Cabin=st.text_input("Cabin(eg:C85)","None")

    if st.button('Titanic Survival Test'):
        sur_pred=grid.predict([[Fare, Age, Parch, SibSp, Cabin, Embarked, Sex]])

        if sur_pred[0]==1:
            sur_dia="Survived"
        else:
            sur_dia="Not Survived"
            
        st.success(sur_dia)   
            
