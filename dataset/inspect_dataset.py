
import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/WELFake_Dataset.csv")

# Display the first 5 records
print("\nFIRST 5 NEWS ARTICLES:")
print(df.head())

# Display dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# Display column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Display information about the dataset
print("\nDATASET INFORMATION:")
df.info()

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Check label distribution
print("\nLABEL DISTRIBUTION:")
print(df["label"].value_counts())
