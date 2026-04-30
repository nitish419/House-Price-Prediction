# House Price Prediction using Regression Models 🏠

## Project Overview
This project applies Machine Learning regression techniques to predict house prices based on property attributes like area, bedrooms, location, and age. It serves as an end-to-end data science workflow demonstrating data preprocessing, feature engineering, and model evaluation.

## Problem Statement & Industry Relevance
Real estate pricing is highly subjective. This project automates property valuation, a crucial technology used by prop-tech companies (like Zillow or MagicBricks), banks for mortgage underwriting, and investors for ROI analysis.

## Tech Stack
*   **Language:** Python
*   **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
*   **Algorithms:** Linear Regression, Random Forest Regressor

## Methodology
1. **Data Preprocessing:** Handled missing values and scaled numerical features.
2. **Feature Engineering:** Applied One-Hot Encoding to categorical variables (Location).
3. **Modeling:** Trained regression models using an 80/20 train-test split via a Scikit-Learn Pipeline.
4. **Evaluation:** Measured performance using MAE, RMSE, and R² Score.

## Results
*   **Random Forest R² Score:** (Add your score here, e.g., 0.96)
*   The model successfully predicts realistic property prices based on unseen data.

## How to Run
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the script: `python main.py`

## Screenshots
*(Upload your images to the repo and link them here)*
*   ![Price Distribution](images/price_distribution.png)
*   ![Correlation Heatmap](images/correlation_heatmap.png)
*   ![Actual vs Predicted](images/actual_vs_predicted.png)