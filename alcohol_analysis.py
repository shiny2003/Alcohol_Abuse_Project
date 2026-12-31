import pandas as pd

# Read the dataset
df = pd.read_csv("DS25_alcohol_abuse.csv")
# Display first five rows
print("First five rows:")
print(df.head())

# Display dataset information
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 2: DATA CLEANING

print("\n--- DATA CLEANING ---")

# Check duplicate records
print("Duplicate records:")
print(df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Check data types
print("\nData types:")
print(df.dtypes)

# Check statistical information
print("\nStatistical summary:")
print(df.describe())

# Check final dataset size
print("\nFinal dataset shape:")
print(df.shape)

# Save cleaned dataset
df.to_csv("cleaned_alcohol_abuse.csv", index=False)

print("\nCleaned dataset saved successfully!")
# STEP 3: DATA VISUALIZATION

import matplotlib.pyplot as plt
import seaborn as sns

# Graph 1: Abuse label count
plt.figure(figsize=(6, 4))
sns.countplot(x='abuse', data=df)
plt.title("Count of Abuse Labels")
plt.xlabel("Abuse Label")
plt.ylabel("Number of Records")
plt.show()

# Graph 2: Age distribution
plt.figure(figsize=(6, 4))
plt.hist(df['age'], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Graph 3: Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Dataset Correlation Heatmap")
plt.show()
# STEP 4: MACHINE LEARNING

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Separate input and output
X = df.drop('abuse', axis=1)
y = df['abuse']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate model
print("\n--- MACHINE LEARNING RESULTS ---")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# STEP 5: FEATURE IMPORTANCE

import pandas as pd
import matplotlib.pyplot as plt

# Get feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

# Select top 10 important features
importance = importance.sort_values(
    ascending=False
).head(10)

# Create graph
plt.figure(figsize=(10, 6))

importance.sort_values().plot(kind='barh')

plt.title("Top 10 Important Features")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.tight_layout()
plt.show()
# STEP 6: SAVE MACHINE LEARNING MODEL

import joblib

# Save the trained model
joblib.dump(model, "alcohol_abuse_model.pkl")

print("\nMachine Learning Model Saved Successfully!")

# Save feature names
joblib.dump(list(X.columns), "feature_names.pkl")

print("Feature Names Saved Successfully!")
# STEP 7: LOAD AND TEST SAVED MODEL

import joblib

# Load saved model
loaded_model = joblib.load("alcohol_abuse_model.pkl")

print("\nSaved Model Loaded Successfully!")

# Test using sample records from test dataset
sample_data = X_test.head(5)

# Make predictions
predictions = loaded_model.predict(sample_data)

print("\nSample Predictions:")
print(predictions)

print("\nActual Values:")
print(y_test.head(5).values)