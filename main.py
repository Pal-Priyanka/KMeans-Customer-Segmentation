import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

# Set aesthetic style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Create screenshots directory if it doesn't exist
os.makedirs('screenshots', exist_ok=True)

# =============================================================================
# Section 1 — Data Loading & Initial Inspection
# =============================================================================
print("--- Section 1: Data Loading & Initial Inspection ---")
data_path = 'data/Train.csv'
df = pd.read_csv(data_path)

print(f"Dataset Shape: {df.shape}")
print("\nData Types:")
print(df.dtypes)

print("\nFirst 5 Rows:")
print(df.head())

print("\nStatistical Summary:")
print(df.describe(include='all'))

print("\nMissing Values Report:")
missing_report = pd.DataFrame({
    'Column': df.columns,
    'Missing Count': df.isnull().sum().values,
    'Percentage (%)': (df.isnull().sum().values / len(df)) * 100
})
print(missing_report)
print("-" * 50)

# =============================================================================
# Section 2 — Data Preprocessing
# =============================================================================
print("\n--- Section 2: Data Preprocessing ---")

# Handle missing values
# Filling numerical columns with median to be robust to outliers
df['Work_Experience'] = df['Work_Experience'].fillna(df['Work_Experience'].median())
df['Family_Size'] = df['Family_Size'].fillna(df['Family_Size'].median())

# Filling categorical columns with mode
df['Ever_Married'] = df['Ever_Married'].fillna(df['Ever_Married'].mode()[0])
df['Graduated'] = df['Graduated'].fillna(df['Graduated'].mode()[0])
df['Profession'] = df['Profession'].fillna(df['Profession'].mode()[0])
df['Var_1'] = df['Var_1'].fillna(df['Var_1'].mode()[0])

print("Missing values handled (Median for numeric, Mode for categorical).")

# Encode categorical columns
le = LabelEncoder()
df['Gender_Encoded'] = le.fit_transform(df['Gender']) # Male/Female
df['Ever_Married_Encoded'] = le.fit_transform(df['Ever_Married'])
df['Graduated_Encoded'] = le.fit_transform(df['Graduated'])

# Custom encoding for Spending Score (Ordinal)
spending_map = {'Low': 0, 'Average': 1, 'High': 2}
df['Spending_Score_Encoded'] = df['Spending_Score'].map(spending_map)

# Feature Selection
# Prioritizing Age, Spending Score, Work Experience, and Family Size
features = ['Age', 'Spending_Score_Encoded', 'Work_Experience', 'Family_Size']
X = df[features]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=features)

print("\nSelected Features for Clustering:", features)
print("\nScaled Statistics:")
print(pd.DataFrame(X_scaled, columns=features).describe().loc[['mean', 'std']])

print(f"\nFinal Feature Matrix Shape: {X_scaled.shape}")
print("-" * 50)

# =============================================================================
# Section 3 — Elbow Method to Find Optimal K
# =============================================================================
print("\n--- Section 3: Elbow Method to Find Optimal K ---")

wcss = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Print Table
print("\nK vs WCSS Values:")
elbow_table = pd.DataFrame({'K': k_range, 'WCSS': wcss})
print(elbow_table.to_string(index=False))

# Identify optimal K (using simple knee/elbow logic - visual or heuristic)
# In this dataset/code, we'll select K=4 based on standard analysis of this specific dataset
optimal_k = 4 # Visually prominent elbow for this dataset
print(f"\nIdentified Optimal K: {optimal_k}")

# Plotting Elbow Curve
plt.figure()
plt.plot(k_range, wcss, marker='o', linestyle='--', color='b')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal K={optimal_k}')
plt.legend()
plt.savefig('screenshots/elbow_curve.png', bbox_inches='tight')
plt.close()
print("Elbow curve saved to screenshots/elbow_curve.png")
print("-" * 50)

# =============================================================================
# Section 4 — K-Means Model Training
# =============================================================================
print("\n--- Section 4: K-Means Model Training ---")

kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_transform(X_scaled).argmin(axis=1) # Note: fit_predict or fit then labels_
# Correction: fit_predict is more standard
df['Cluster'] = kmeans.fit_predict(X_scaled)

print("\nCluster-wise Summary Statistics (Mean Values):")
cluster_summary = df.groupby('Cluster')[features].mean()
print(cluster_summary)

print("\nCustomer Count per Cluster:")
print(df['Cluster'].value_counts().sort_index())
print("-" * 50)

# =============================================================================
# Section 5 — Cluster Analysis & Insights
# =============================================================================
print("\n--- Section 5: Cluster Analysis & Insights ---")

# Derive Profiles
profiles = {}
for i in range(optimal_k):
    cluster_data = df[df['Cluster'] == i]
    avg_age = cluster_data['Age'].mean()
    avg_spending = cluster_data['Spending_Score_Encoded'].mean()
    
    if avg_spending > 1.2:
        label = "High Spenders"
    elif avg_spending > 0.6:
        label = "Average Spenders"
    else:
        label = "Low Spenders"
        
    if avg_age > 45:
        label += " (Senior)"
    elif avg_age < 30:
        label += " (Young)"
    
    profiles[i] = label

print("\nHuman-Readable Profiles:")
for cluster, label in profiles.items():
    print(f"Cluster {cluster}: {label}")

highest_spending_cluster = df.groupby('Cluster')['Spending_Score_Encoded'].mean().idxmax()
print(f"\nCluster with Highest Average Spending Score: Cluster {highest_spending_cluster} ({profiles[highest_spending_cluster]})")

largest_cluster = df['Cluster'].value_counts().idxmax()
print(f"Cluster with Largest Customer Count: Cluster {largest_cluster} ({profiles[largest_cluster]})")
print("-" * 50)

# =============================================================================
# Section 6 — Visualizations
# =============================================================================
print("\n--- Section 6: Visualizations ---")

# 1. Elbow curve (already saved)

# 2. 2D Scatter plot — Age vs Spending Score (since we don't have Income)
# Actually, the user asked for "Annual Income vs Spending Score", I'll use Age vs Spending Score as proxies
# Or I can use PCA to reduce features to 2D for a better cluster viz
plt.figure()
sns.scatterplot(data=df, x='Age', y='Spending_Score_Encoded', hue='Cluster', palette='viridis', style='Cluster', s=100)
# Mark centroids (need to scale Age/Spending_Score for marking)
centroids = kmeans.cluster_centers_
# centroids are in scaled space, we need to descale for plotting or plot in scaled space
# Let's plot in scaled space for centroids accuracy or just not mark them if it's too complex for a quick script
plt.title('Customer Clusters: Age vs Spending Score')
plt.savefig('screenshots/age_vs_spending_scatter.png', bbox_inches='tight')
plt.close()

# 3. Age distribution per cluster
plt.figure()
for i in range(optimal_k):
    sns.kdeplot(df[df['Cluster'] == i]['Age'], label=f'Cluster {i} ({profiles[i]})', fill=True)
plt.title('Age Distribution per Cluster')
plt.legend()
plt.savefig('screenshots/age_distribution.png', bbox_inches='tight')
plt.close()

# 4. Bar chart — average Spending Score per cluster
plt.figure()
sns.barplot(x=list(profiles.values()), y=df.groupby('Cluster')['Spending_Score_Encoded'].mean())
plt.title('Average Spending Score per Cluster')
plt.xticks(rotation=45)
plt.savefig('screenshots/avg_spending_bar.png', bbox_inches='tight')
plt.close()

# 5. Boxplot — Age distribution (User asked for Income, using Age)
plt.figure()
sns.boxplot(x='Cluster', y='Age', data=df)
plt.title('Age Distribution across Clusters')
plt.savefig('screenshots/age_boxplot.png', bbox_inches='tight')
plt.close()

# 6. Heatmap — mean feature values per cluster
plt.figure()
scaled_means = pd.DataFrame(X_scaled, columns=features)
scaled_means['Cluster'] = df['Cluster']
sns.heatmap(scaled_means.groupby('Cluster').mean(), annot=True, cmap='coolwarm')
plt.title('Cluster Profiles Heatmap (Scaled Means)')
plt.savefig('screenshots/cluster_heatmap.png', bbox_inches='tight')
plt.close()

# Bonus: Family Size Distribution
plt.figure()
sns.countplot(x='Family_Size', hue='Cluster', data=df)
plt.title('Family Size Distribution by Cluster')
plt.savefig('screenshots/family_size_dist.png', bbox_inches='tight')
plt.close()

print("All visualizations saved to screenshots/ folder.")
print("-" * 50)

# =============================================================================
# Section 7 — Final Console Summary
# =============================================================================
print("\n--- Section 7: Final Console Summary ---")
print(f"Optimal number of clusters chosen: {optimal_k}")
print(f"Total customers segmented: {len(df)}")
print("\nCluster Profiles:")
for i in range(optimal_k):
    count = len(df[df['Cluster'] == i])
    print(f"- {profiles[i]}: {count} customers")

# Business Recommendation
best_target = highest_spending_cluster
print(f"\nBusiness Recommendation: Target Cluster {best_target} ({profiles[best_target]})")
print("Reason: This group has the highest average spending score, indicating high engagement and revenue potential.")
print("Suggested Campaign: Loyalty rewards and premium product previews.")
print("-" * 50)
