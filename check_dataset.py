
import pandas as pd
import numpy as np

file_path = "tsp_data_100_distance_matrix (1).csv"

df = pd.read_csv(file_path, index_col=0)

distance_matrix = df.to_numpy(dtype=float)

print("DATASET INFORMATION")
print("-------------------")

print("Number of cities:", len(df))
print("Matrix shape:", distance_matrix.shape)
print("Missing values:", df.isna().sum().sum())
print("Symmetric:", np.allclose(distance_matrix, distance_matrix.T))
print("Diagonal is zero:", np.allclose(np.diag(distance_matrix), 0))
print("Minimum distance:", distance_matrix.min())
print("Maximum distance:", distance_matrix.max())

print("\nFirst 5 city names:")
print(df.index[:5].tolist())

print("\nDATASET CHECK COMPLETED!")

