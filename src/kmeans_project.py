"""
K-Means Clustering Project: House Grouping System
This project uses K-Means to classify houses by region and median income,
then trains a supervised model on the generated clusters.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import joblib
import os

# ============================================================================
# STEP 1: LOAD AND PREPARE THE DATASET
# ============================================================================

print("STEP 1: Loading and preparing the dataset...")
print("-" * 60)

# Load the dataset from scikit-learn
from sklearn.datasets import fetch_california_housing
housing_data = fetch_california_housing()
df = pd.DataFrame(housing_data.data, columns=housing_data.feature_names)
df['target'] = housing_data.target

# Display basic info
print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:\n{df.head()}")
print(f"\nColumn names:\n{df.columns.tolist()}")

# Select only the columns we need: Latitude, Longitude, MedInc
X = df[['Latitude', 'Longitude', 'MedInc']].copy()

# Check for missing values
print(f"\nMissing values:\n{X.isnull().sum()}")

# Split into train and test sets (80-20 split)
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Scale the features for K-Means
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# STEP 2: BUILD K-MEANS MODEL WITH 6 CLUSTERS
# ============================================================================

print("\n" + "=" * 60)
print("STEP 2: Building K-Means model with 6 clusters...")
print("-" * 60)

# Train K-Means with 6 clusters
kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
X_train['cluster'] = kmeans.fit_predict(X_train_scaled)

print(f"K-Means model trained successfully!")
print(f"\nCluster distribution in training set:")
print(X_train['cluster'].value_counts().sort_index())

# Predict clusters for test set
X_test['cluster'] = kmeans.predict(X_test_scaled)

print(f"\nCluster distribution in test set:")
print(X_test['cluster'].value_counts().sort_index())

# ============================================================================
# STEP 2b: VISUALIZE CLUSTERS
# ============================================================================

print("\n" + "=" * 60)
print("Creating visualization of clusters...")
print("-" * 60)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot training clusters
scatter1 = axes[0].scatter(
    X_train['Longitude'], X_train['Latitude'],
    c=X_train['cluster'], cmap='viridis', alpha=0.6, s=20,
    label='Training data'
)
axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')
axes[0].set_title('K-Means Clusters - Training Set (6 Clusters)')
axes[0].legend()
plt.colorbar(scatter1, ax=axes[0], label='Cluster')

# Plot training + test clusters
scatter2_train = axes[1].scatter(
    X_train['Longitude'], X_train['Latitude'],
    c=X_train['cluster'], cmap='viridis', alpha=0.6, s=20,
    label='Training data'
)
scatter2_test = axes[1].scatter(
    X_test['Longitude'], X_test['Latitude'],
    c=X_test['cluster'], cmap='viridis', alpha=0.3, s=20, marker='^',
    label='Test data'
)
axes[1].set_xlabel('Longitude')
axes[1].set_ylabel('Latitude')
axes[1].set_title('K-Means Clusters - Training + Test Sets')
axes[1].legend()
plt.colorbar(scatter2_train, ax=axes[1], label='Cluster')

plt.tight_layout()
plt.savefig('../data/processed/kmeans_clusters.png', dpi=100, bbox_inches='tight')
print("Plot saved to: data/processed/kmeans_clusters.png")
plt.close()

# ============================================================================
# STEP 3: ANALYSIS OF RESULTS
# ============================================================================

print("\n" + "=" * 60)
print("STEP 3: Analysis of K-Means Results")
print("-" * 60)

print("\nWhat we observe:")
print("1. The dataset is split geographically across California")
print("2. Six distinct clusters are formed based on location (Latitude/Longitude)")
print("3. Each cluster represents a different geographic region")
print("4. Median Income (MedInc) varies within clusters but is concentrated in them")
print("5. Test set predictions align well with training clusters")

cluster_stats = X_train.groupby('cluster')[['Latitude', 'Longitude', 'MedInc']].agg(['mean', 'std'])
print(f"\nCluster Statistics (Training Set):")
print(cluster_stats)

# ============================================================================
# STEP 4: TRAIN SUPERVISED CLASSIFICATION MODEL
# ============================================================================

print("\n" + "=" * 60)
print("STEP 4: Training Supervised Classification Model...")
print("-" * 60)

# Prepare data for supervised learning
# Features: Latitude, Longitude, MedInc
# Target: Cluster (from K-Means)

X_train_features = X_train[['Latitude', 'Longitude', 'MedInc']].values
y_train = X_train['cluster'].values

X_test_features = X_test[['Latitude', 'Longitude', 'MedInc']].values
y_test = X_test['cluster'].values

# Train Random Forest Classifier (good for multi-class classification)
print("\nTraining Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_features, y_train)

# Make predictions
y_pred_train = rf_model.predict(X_train_features)
y_pred_test = rf_model.predict(X_test_features)

# Calculate accuracy
train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred_test)

print(f"\nModel Performance:")
print(f"Training Accuracy: {train_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Detailed classification report
print(f"\n--- Classification Report (Test Set) ---")
print(classification_report(y_test, y_pred_test))

# Feature importance
feature_names = ['Latitude', 'Longitude', 'MedInc']
feature_importance = rf_model.feature_importances_

print(f"\n--- Feature Importance ---")
for name, importance in zip(feature_names, feature_importance):
    print(f"{name:12s}: {importance:.4f}")

# Visualize feature importance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Feature importance bar plot
axes[0].barh(feature_names, feature_importance, color='steelblue')
axes[0].set_xlabel('Importance')
axes[0].set_title('Feature Importance - Random Forest Classifier')
axes[0].invert_yaxis()

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_test)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1], cbar=True)
axes[1].set_xlabel('Predicted Cluster')
axes[1].set_ylabel('True Cluster')
axes[1].set_title('Confusion Matrix - Test Set')

plt.tight_layout()
plt.savefig('../data/processed/supervised_model_analysis.png', dpi=100, bbox_inches='tight')
print("\nPlot saved to: data/processed/supervised_model_analysis.png")
plt.close()

# ============================================================================
# STEP 5: SAVE THE MODELS
# ============================================================================

print("\n" + "=" * 60)
print("STEP 5: Saving Models...")
print("-" * 60)

models_dir = '../models'
os.makedirs(models_dir, exist_ok=True)

# Save K-Means model
kmeans_path = os.path.join(models_dir, 'kmeans_model.pkl')
joblib.dump(kmeans, kmeans_path)
print(f"K-Means model saved to: {kmeans_path}")

# Save scaler
scaler_path = os.path.join(models_dir, 'scaler.pkl')
joblib.dump(scaler, scaler_path)
print(f"Scaler saved to: {scaler_path}")

# Save Random Forest model
rf_path = os.path.join(models_dir, 'random_forest_classifier.pkl')
joblib.dump(rf_model, rf_path)
print(f"Random Forest model saved to: {rf_path}")

# Save processed data with cluster labels
X_train.to_csv('../data/processed/train_with_clusters.csv', index=False)
X_test.to_csv('../data/processed/test_with_clusters.csv', index=False)
print(f"\nTrain data with clusters saved to: data/processed/train_with_clusters.csv")
print(f"Test data with clusters saved to: data/processed/test_with_clusters.csv")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 60)
print(f"\nSummary:")
print(f"- Loaded housing dataset with {df.shape[0]} records")
print(f"- Split into {X_train.shape[0]} training and {X_test.shape[0]} test samples")
print(f"- K-Means clustering with 6 clusters achieved")
print(f"- Random Forest classifier trained with {test_accuracy:.2%} test accuracy")
print(f"- Both models saved to {models_dir}/")
print(f"- Visualizations saved to data/processed/")
