import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# --- Page Configuration ---
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

# --- Helper Functions with Caching ---
# Caching prevents the app from reloading data and retraining the model on every click
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/housing_data.csv')
        return df
    except FileNotFoundError:
        st.error("Dataset not found! Please run main.py first to generate data/housing_data.csv.")
        st.stop()

@st.cache_resource
def train_model(df):
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    numeric_features = ['Area_sqft', 'Bedrooms', 'Bathrooms', 'Age_Years']
    categorical_features = ['Location']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])
    
    model.fit(X_train, y_train)
    
    # Calculate metrics
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    return model, r2, mae

# --- Load Data & Train Model ---
df = load_data()
model, r2, mae = train_model(df)

# --- App Layout ---
st.title("🏠 Real Estate Price Prediction App")
st.markdown("Predict the estimated market value of a property based on its features using Machine Learning.")

# Sidebar for User Inputs
st.sidebar.header("Property Details")
st.sidebar.write("Adjust the parameters below to see the predicted price.")

def user_input_features():
    location = st.sidebar.selectbox("Location", ('Hinjewadi', 'Viman Nagar', 'Kalyani Nagar', 'Kothrud'))
    area = st.sidebar.slider("Area (sq ft)", min_value=500, max_value=5000, value=1200, step=50)
    bedrooms = st.sidebar.slider("Bedrooms", min_value=1, max_value=6, value=2)
    bathrooms = st.sidebar.slider("Bathrooms", min_value=1, max_value=5, value=2)
    age = st.sidebar.slider("Age of Property (Years)", min_value=0, max_value=30, value=5)
    
    data = {
        'Area_sqft': area,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Age_Years': age,
        'Location': location
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# Display User Input
st.subheader("Selected Property Features")
st.write(input_df)

# --- Prediction Logic ---
prediction = model.predict(input_df)

# Display Prediction visually
st.subheader("Estimated Property Value")
st.metric(label="Predicted Price (₹)", value=f"₹{prediction[0]:,.2f}")

st.markdown("---")

# --- Interactive Visualizations ---
st.header("📊 Market Insights & Data Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Price Distribution")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df['Price'], kde=True, color='blue', ax=ax)
    ax.set_title('Distribution of House Prices')
    ax.set_xlabel('Price (₹)')
    st.pyplot(fig)

with col2:
    st.subheader("Average Price by Location")
    fig, ax = plt.subplots(figsize=(6, 4))
    avg_price = df.groupby('Location')['Price'].mean().sort_values(ascending=False)
    sns.barplot(x=avg_price.index, y=avg_price.values, palette='viridis', ax=ax)
    ax.set_title('Average Property Price per Neighborhood')
    ax.set_ylabel('Average Price (₹)')
    plt.xticks(rotation=45)
    st.pyplot(fig)

# --- Model Performance ---
st.sidebar.markdown("---")
st.sidebar.header("Model Performance")
st.sidebar.write(f"**Algorithm:** Random Forest")
st.sidebar.write(f"**R² Score:** {r2:.3f}")
st.sidebar.write(f"**Mean Absolute Error:** ₹{mae:,.0f}")