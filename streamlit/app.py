import streamlit as st
import pandas as pd
import numpy as np

st.title("Hello from Streamlit")

df = pd.DataFrame({
    'First column': [1, 2, 3, 4],
    'Secon Column': [10, 20, 30, 40]
})

st.write("DataFrame")
st.write(df)

# chart data

chart_data = pd.DataFrame(
    np.random.rand(20, 3), columns=['a', 'b', 'c']
)


st.line_chart(chart_data)
