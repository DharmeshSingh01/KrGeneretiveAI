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


df, target_name = load_data()

model = RandomForestClassifier()
model.fit(df.iloc[:, :-1], df['species'])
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


# name = st.text_input("Enter Your name")
# age = st.slider("select your age", 0, 100, 25)

# if name:
#     st.write(f"Hello, {name}")

# if age:
#     st.write(f"Your age is {age}")

# data = {
#     "Name": ["John", "Max", "TOM", "Morish"],
#     "Age": [24, 26, 34, 41],
#     "City": ["NY", "LA", "chicago", "houston"]
# }
# df = pd.DataFrame(data)
# df.to_csv("SampleData.csv")
# st.write(df)

# updf = st.file_uploader("Choose a csv file", type="csv")
# if updf is not None:
#     df = pd.read_csv(updf)
#     st.write(df)
