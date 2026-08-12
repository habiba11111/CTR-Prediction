import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import streamlit as st
import warnings
warnings.filterwarnings('ignore')

st.title("Logistic Regression Model for Ad Click Prediction")
st.write("This model predicts whether a user will click on an advertisement based on their demographic and usage data.")

df = pd.read_csv(r'C:\Users\dell\AI&ML-Route\session12\advertising2.csv')
x = df[['Daily Time Spent on Site',
        'Age',  
        'Area Income',
        'Daily Internet Usage',
        'Male']]
y = df['Clicked on Ad']

st.write("Dataset Overview:")
st.write(x.head())

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

st.write("Now you can enter data to see the prediction...")
st.write("Please enter the following details:")

daily_time_spent = st.number_input("Daily Time Spent on Site")
age = st.number_input("Age")
area_income = st.number_input("Area Income")
daily_internet_usage = st.number_input("Daily Internet Usage")
male = st.selectbox("Male", [0, 1])

model = LogisticRegression()
model.fit(x_train, y_train)
ypred = model.predict(x_test)
accuracy = accuracy_score(y_test, ypred)


if st.button("Predict"):
    user_data = [[
        daily_time_spent,
        age,
        area_income,
        daily_internet_usage,
        male
    ]]
    prediction = model.predict(user_data)

    if prediction[0] == 1:
        st.success("The user is likely to CLICK on the advertisement! 🎉")
    else:
        st.error("The user is NOT likely to click on the advertisement.")
    st.balloons()    

