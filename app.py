# Assignment: Data Analysis and Visualization with Pandas & Matplotlib

# -----------------------------
# 1. Import Libraries
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -----------------------------
# 2. Load Dataset with Error Handling
# -----------------------------
try:
    iris = load_iris(as_frame=True)  # load iris dataset as dataframe
    df = iris.frame                  # pandas DataFrame

    print("✅ Dataset successfully loaded!\n")

except FileNotFoundError:
    print("❌ Error: File not found.")
except Exception as e:
    print(f"❌ An error occurred while loading dataset: {e}")

# -----------------------------
# 3. Data Exploration
# -----------------------------
print("First 5 rows of dataset:")
print(df.head(), "\n")

print("Dataset Info:")
print(df.info(), "\n")

print("Summary Statistics:")
print(df.describe(), "\n")

print("Missing Values per Column:")
print(df.isnull().sum(), "\n")

# -----------------------------
# 4. Basic Data Analysis
# -----------------------------
print("Target Classes (Species):")
print(df['target'].value_counts(), "\n")

# Map target numbers to species names
df['species'] = df['target'].map({i: name for i, name in enumerate(iris.target_names)})

print("Species Distribution:")
print(df['species'].value_counts(), "\n")

# -----------------------------
# 5. Visualizations

# Histogram of Sepal Length
plt.figure(figsize=(6,4))
plt.hist(df['sepal length (cm)'], bins=20, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# Bar chart of species counts
plt.figure(figsize=(6,4))
df['species'].value_counts().plot(kind='bar', color=["tomato","orange","green"])
plt.title("Count of Each Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.show()

# Pairplot using Seaborn
sns.pairplot(df, hue="species", diag_kind="hist")
plt.suptitle("Pairwise Feature Relationships by Species", y=1.02)
plt.show()

# Boxplot of petal length by species
plt.figure(figsize=(6,4))
sns.boxplot(x="species", y="petal length (cm)", data=df, palette="Set2")
plt.title("Petal Length Distribution by Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 6. Observations / Finding
print("🔎 Observations:")
print("- Dataset has", df.shape[0], "rows and", df.shape[1], "columns (including target).")
print("- No missing values were detected.")
print("- Species are balanced: 50 samples each of Setosa, Versicolor, and Virginica.")
print("- Sepal and petal measurements differ clearly across species (see boxplots & pairplot).")
print("- Petal length/width are good indicators for differentiating species.")
