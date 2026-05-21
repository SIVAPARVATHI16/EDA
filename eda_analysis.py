import pandas as pd
import matplotlib.pyplot as plt

# LOAD DATASET
print("Loading Dataset...\n")
df = pd.read_csv("raw_data.csv")

# BASIC INFORMATION
print("First 5 Rows\n")
print(df.head())

print("\nDataset Info\n")
print(df.info())

print("\nStatistical Summary\n")
print(df.describe())

print("\nMissing Values\n")
print(df.isnull().sum())

print("\nDataset Shape\n")
print(df.shape)

# DATA CLEANING
df.drop_duplicates(inplace=True)
print("\nDuplicates Removed")

# SALES BY CATEGORY
category_sales = df.groupby('Category')['Sales'].sum()
plt.figure(figsize=(6,5))
category_sales.plot(kind='bar')
plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.savefig("category_analysis.png")
plt.close()

# SALES DISTRIBUTION
plt.figure(figsize=(6,5))
plt.hist(df['Sales'], bins=5)
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.savefig("sales_distribution.png")
plt.close()

# CORRELATION HEATMAP
numeric_df = df[['Sales', 'Profit', 'Quantity']]
correlation = numeric_df.corr()
plt.figure(figsize=(5,4))
plt.imshow(correlation, cmap='coolwarm')
plt.colorbar()
plt.xticks(range(len(correlation.columns)), correlation.columns)
plt.yticks(range(len(correlation.columns)), correlation.columns)
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.close()

# KEY INSIGHTS
print("\nKEY INSIGHTS\n")
best_category = (
df.groupby('Category')['Sales'].sum().idxmax())
print(f"Highest Sales Category: {best_category}")
best_region = (df.groupby('Region')['Profit'].sum().idxmax())
print(f"Highest Profit Region: {best_region}")

# SAVE CLEANED DATA
df.to_csv("cleaned_data.csv",index=False)
print("\nEDA Project Completed Successfully")