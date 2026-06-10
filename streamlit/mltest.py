import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

st.title("Streamlit Text Input and other control")


@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)  # type: ignore
    df['species'] = iris.target  # type: ignore
    return df, iris.target_names  # type: ignore

# --- NEW: Cache the model training! ---


@st.cache_resource
def train_model(data):
    rf_model = RandomForestClassifier()
    rf_model.fit(data.iloc[:, :-1], data['species'])
    return rf_model
# --------------------------------------


df, target_name = load_data()

# Load the trained model (it will only compute this once!)
model = train_model(df)

st.sidebar.title("Input Feature")
# ... (Keep your slider code exactly the same below here) ...
st.sidebar.title("Input Feature")
sepal_lenth = st.sidebar.slider("Sepal length", float(
    df['sepal length (cm)'].min()), float(df['sepal length (cm)'].max()))
sepal_width = st.sidebar.slider("Sepal width", float(
    df['sepal width (cm)'].min()), float(df['sepal width (cm)'].max()))
petal_lenth = st.sidebar.slider("Petal length", float(
    df['petal length (cm)'].min()), float(df['petal length (cm)'].max()))
petal_width = st.sidebar.slider("Petal width", float(
    df['petal width (cm)'].min()), float(df['petal width (cm)'].max()))
# input_data = [[sepal_lenth, sepal_width, petal_lenth, petal_width]]
feature_names = df.columns[:-1]
input_data = pd.DataFrame(
    [[sepal_lenth, sepal_width, petal_lenth, petal_width]],
    columns=feature_names
)


prediction = model.predict(input_data)
predicted_species = target_name[prediction[0]]

st.write("Prediction")
st.write(f"The Predicted species is : {predicted_species}")
