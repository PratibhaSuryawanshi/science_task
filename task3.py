# Step 1: Import libraries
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
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Create synthetic dataset
data = {
    'brand': ['Toyota', 'BMW', 'Honda', 'Ford', 'Mercedes', 'Toyota', 'BMW', 'Honda', 'Ford', 'Mercedes'],
    'year': [2015, 2018, 2012, 2014, 2019, 2016, 2017, 2013, 2011, 2020],
    'horsepower': [130, 250, 120, 140, 300, 135, 260, 125, 145, 310],
    'mileage': [80000, 30000, 90000, 85000, 20000, 78000, 35000, 92000, 87000, 15000],
    'goodwill': [7, 9, 6, 7, 9, 8, 9, 6, 7, 10],
    'price': [15000, 35000, 12000, 14000, 40000, 15500, 34000, 11000, 13000, 42000]
}

df = pd.DataFrame(data)
print("Sample Dataset:")
print(df)

# Step 3: Feature/target split
X = df.drop('price', axis=1)
y = df['price']

# Step 4: Preprocessing with ColumnTransformer
numeric_features = ['year', 'horsepower', 'mileage', 'goodwill']
categorical_features = ['brand']

numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Step 5: Define pipeline and model
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Step 6: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 7: Train the model
model.fit(X_train, y_train)

# Step 8: Predictions and Evaluation
y_pred = model.predict(X_test)
print("\nPredicted Prices:", y_pred)
print("Actual Prices:   ", list(y_test))

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Squared Error: {mse:.2f}")
print(f"R^2 Score: {r2:.2f}")

# Step 9: Visualize Predictions
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, color='blue', edgecolor='black')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.grid(True)
plt.show()