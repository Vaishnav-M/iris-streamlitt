import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# Load data and train model
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
model = RandomForestClassifier()
model.fit(X, y)

st.title("Iris Flower Predictor")

sepal_l = st.slider("Sepal length (cm)", 4.0, 8.0, 5.1)
sepal_w = st.slider("Sepal width (cm)", 2.0, 4.5, 3.5)
petal_l = st.slider("Petal length (cm)", 1.0, 7.0, 1.4)
petal_w = st.slider("Petal width (cm)", 0.1, 2.5, 0.2)

if st.button("Predict"):
    pred = model.predict([[sepal_l, sepal_w, petal_l, petal_w]])[0]
    st.success(f"Predicted species: {iris.target_names[pred]}")
