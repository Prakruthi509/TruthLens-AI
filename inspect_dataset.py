
import pandas as pd

# Load the original dataset
df = pd.read_csv("dataset/WELFake_Dataset.csv")

print("\nFIRST 5 NEWS ARTICLES:")
print(df.head())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATASET INFORMATION:")
df.info()

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nLABEL DISTRIBUTION:")
print(df["label"].value_counts())
