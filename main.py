import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# Create directories
os.makedirs('data', exist_ok=True)
os.makedirs('images', exist_ok=True)

# ---------------------------------------------------------
# Phase 2: Synthetic Dataset Creation
# ---------------------------------------------------------
print("Generating Synthetic Housing Data...")
np.random.seed(42)
n_samples = 1000

areas = np.random.normal(1500, 500, n_samples).astype(int)
bedrooms = np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.1, 0.4, 0.3, 0.15, 0.05])
bathrooms = bedrooms - np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
bathrooms = np.where(bathrooms < 1, 1, bathrooms)
ages = np.random.randint(0, 30, n_samples)
locations = np.random.choice(['Hinjewadi', 'Viman Nagar', 'Kalyani Nagar', 'Kothrud'], n_samples)

# Calculate Base Price (Rule-based for synthetic data)
base_prices = {'Hinjewadi': 5500, 'Viman Nagar': 7000, 'Kalyani Nagar': 8500, 'Kothrud': 6000}
price = (
    (areas * np.vectorize(base_prices.get)(locations)) + 
    (bedrooms * 300000) + 
    (bathrooms * 150000) - 
    (ages * 20000) + 
    np.random.normal(0, 200000, n_samples) # Add some noise
)

df = pd.DataFrame({
    'Area_sqft': areas,
    'Bedrooms': bedrooms,
    'Bathrooms': bathrooms,
    'Age_Years': ages,
    'Location': locations,
    'Price': price
})

df.to_csv('data/housing_data.csv', index=False)
print("Data saved to data/housing_data.csv\n")

# ---------------------------------------------------------
# Phase 4: Exploratory Data Analysis (EDA)
# ---------------------------------------------------------
print("Performing EDA...")
plt.figure(figsize=(8, 5))
sns.histplot(df['Price'], kde=True, color='blue')
plt.title('Distribution of House Prices')
plt.xlabel('Price')
plt.tight_layout()
plt.savefig('images/price_distribution.png')
plt.close()

# Only correlate numeric columns
numeric_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('images/correlation_heatmap.png')
plt.close()

# ---------------------------------------------------------
# Phase 5 & 6: Feature Engineering & Model Training
# ---------------------------------------------------------
print("Training Models...")
X = df.drop('Price', axis=1)
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing Pipeline
numeric_features = ['Area_sqft', 'Bedrooms', 'Bathrooms', 'Age_Years']
categorical_features = ['Location']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Model 1: Linear Regression
lr_model = Pipeline(steps=[('preprocessor', preprocessor),
                           ('regressor', LinearRegression())])
lr_model.fit(X_train, y_train)

# Model 2: Random Forest
rf_model = Pipeline(steps=[('preprocessor', preprocessor),
                           ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])
rf_model.fit(X_train, y_train)

# ---------------------------------------------------------
# Phase 7: Model Evaluation
# ---------------------------------------------------------
y_pred_rf = rf_model.predict(X_test)

print("Random Forest Evaluation:")
print(f"MAE:  ₹{mean_absolute_error(y_test, y_pred_rf):,.2f}")
print(f"RMSE: ₹{np.sqrt(mean_squared_error(y_test, y_pred_rf)):,.2f}")
print(f"R² Score: {r2_score(y_test, y_pred_rf):.4f}\n")

# Plot Actual vs Predicted
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred_rf, alpha=0.5, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Actual vs Predicted Prices (Random Forest)')
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.tight_layout()
plt.savefig('images/actual_vs_predicted.png')
plt.close()

# ---------------------------------------------------------
# Phase 8: Price Prediction (Inference)
# ---------------------------------------------------------
print("Predicting price for a new property...")
new_house = pd.DataFrame({
    'Area_sqft': [1200],
    'Bedrooms': [2],
    'Bathrooms': [2],
    'Age_Years': [5],
    'Location': ['Hinjewadi']
})

predicted_price = rf_model.predict(new_house)
print("\n--- New Property Details ---")
print(new_house.to_string(index=False))
print(f"\n>> Estimated Price: ₹{predicted_price[0]:,.2f}")