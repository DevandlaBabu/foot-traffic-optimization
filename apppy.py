import streamlit as st

st.set_page_config(
    page_title="Foot Traffic Optimization",
    layout="wide"
)

st.title("🚶 Foot Traffic Optimization System")

import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ----------------------------
# DATA GENERATION
# ----------------------------
def generate_data():
    np.random.seed(42)

    dates = [datetime(2020, 1, 1) + timedelta(days=i) for i in range(5 * 365)]
    cities = ['Ahmedabad', 'Surat', 'Vadodara', 'Rajkot', 'Gandhinagar']
    restaurants = ['Starbucks', 'McDonald', 'Dominos', 'KFC', 'Pizza Hut',
                   'Subway', 'Barbeque Nation', 'Havmor', 'Burger King', 'Cafe Coffee Day']

    data = []

    for city in cities:
        for restaurant in restaurants:
            base_traffic = np.random.randint(500, 2000)

            for date in dates:
                temp = np.random.normal(30, 5)
                rainfall = np.random.choice([0, np.random.uniform(0, 50)], p=[0.7, 0.3])
                holiday = np.random.choice(["No", "Yes"], p=[0.85, 0.15])

                weekend_multiplier = 1.5 if date.weekday() >= 5 else 1.0
                holiday_multiplier = 1.8 if holiday == "Yes" else 1.0
                weather_impact = -rainfall * 5 + (35 - temp) * 5
                covid_multiplier = 0.2 if date.year in [2020, 2021] else 1.0

                foot_traffic = (
                    base_traffic *
                    weekend_multiplier *
                    holiday_multiplier *
                    covid_multiplier +
                    weather_impact
                )

                foot_traffic = max(100, int(foot_traffic))

                data.append([
                    date, city, restaurant,
                    round(temp, 2),
                    round(rainfall, 2),
                    holiday,
                    foot_traffic
                ])

    df = pd.DataFrame(
        data,
        columns=['Date', 'City', 'Restaurant', 'Temperature', 'Rainfall', 'Holiday', 'Foot_Traffic']
    )

    df['Date'] = pd.to_datetime(df['Date'])
    return df


data = generate_data()

# ----------------------------
# SIDEBAR FILTERS
# ----------------------------
st.sidebar.header("Filters")

selected_city = st.sidebar.selectbox("Select City", data['City'].unique())
selected_restaurant = st.sidebar.selectbox("Select Restaurant", data['Restaurant'].unique())

start_date = pd.to_datetime(st.sidebar.date_input("Start Date", data['Date'].min()))
end_date = pd.to_datetime(st.sidebar.date_input("End Date", data['Date'].max()))

# ----------------------------
# FILTER DATA
# ----------------------------
filtered_data = data[
    (data['City'] == selected_city) &
    (data['Restaurant'] == selected_restaurant) &
    (data['Date'] >= start_date) &
    (data['Date'] <= end_date)
].copy()

st.dataframe(filtered_data.head())

# ----------------------------
# TIME SERIES
# ----------------------------
st.subheader("📈 Foot Traffic Over Time")

fig = px.line(
    filtered_data,
    x='Date',
    y='Foot_Traffic',
    title=f'{selected_restaurant} in {selected_city}'
)
st.plotly_chart(fig)

# ----------------------------
# TEMPERATURE IMPACT
# ----------------------------
st.subheader("🌡️ Temperature Impact")

fig = px.scatter(
    filtered_data,
    x='Temperature',
    y='Foot_Traffic',
    color='Holiday'
)
st.plotly_chart(fig)

# ----------------------------
# RAINFALL IMPACT
# ----------------------------
st.subheader("🌧️ Rainfall Impact")

fig = px.scatter(
    filtered_data,
    x='Rainfall',
    y='Foot_Traffic',
    color='Holiday'
)
st.plotly_chart(fig)

# ----------------------------
# DISTRIBUTION
# ----------------------------
st.subheader("📊 Foot Traffic Distribution")

fig = px.histogram(filtered_data, x='Foot_Traffic', nbins=30)
st.plotly_chart(fig)

# ----------------------------
# YEARLY TREND
# ----------------------------
st.subheader("📅 Yearly Trends")

filtered_data.loc[:, 'Year'] = filtered_data['Date'].dt.year
yearly_traffic = filtered_data.groupby('Year')['Foot_Traffic'].mean().reset_index()

fig = px.line(yearly_traffic, x='Year', y='Foot_Traffic')
st.plotly_chart(fig)

# ----------------------------
# MONTHLY TREND (SORT FIXED)
# ----------------------------
st.subheader("🗓️ Monthly Trends")

filtered_data.loc[:, 'Month'] = filtered_data['Date'].dt.month

monthly_traffic = (
    filtered_data.groupby('Month')['Foot_Traffic']
    .mean()
    .reset_index()
    .sort_values('Month')
)

fig = px.line(monthly_traffic, x='Month', y='Foot_Traffic')
st.plotly_chart(fig)

# ----------------------------
# ML MODEL
# ----------------------------
st.subheader("🤖 Prediction Model")

X = filtered_data[['Temperature', 'Rainfall']]
y = filtered_data['Foot_Traffic']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

st.write(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
st.write(f"R² Score: {r2_score(y_test, y_pred):.2f}")

# ----------------------------
# RESULT PLOT
# ----------------------------
prediction_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred
})

fig = px.scatter(prediction_df, x='Actual', y='Predicted')
st.plotly_chart(fig)

st.success("✅ Analysis Completed Successfully!")