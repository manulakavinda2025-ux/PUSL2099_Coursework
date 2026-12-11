
import pandas as pd
import numpy as np

# 1. Load distance matrix
file_path = "tsp_data_100_distance_matrix (1).csv"

df = pd.read_csv(file_path, index_col=0)

distance = df.to_numpy(dtype=float)

n = len(distance)

# 2. Prepare training data
X = []
y = []
start_ids = []

# 3. Generate training examples
for start_city in range(n):

    current_city = start_city
    visited = np.zeros(n, dtype=float)

    visited[current_city] = 1

    # Each starting city produces 99 decisions
    for step in range(n - 1):

        # Input features
        current_one_hot = np.zeros(n)
        current_one_hot[current_city] = 1

        normalized_distances = distance[current_city] / distance.max()

        features = np.concatenate([
            current_one_hot,
            visited,
            normalized_distances
        ])

        # Find nearest unvisited city
        available = np.where(visited == 0)[0]

        next_city = available[
            np.argmin(distance[current_city, available])
        ]

        # Store input and correct output
        X.append(features)
        y.append(next_city)
        start_ids.append(start_city)

        # Update visited cities
        visited[next_city] = 1
        current_city = next_city

# 4. Convert to NumPy arrays
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
start_ids = np.array(start_ids, dtype=np.int64)

# 5. Save training dataset
np.savez_compressed(
    "mlp_training_data.npz",
    X=X,
    y=y,
    start_ids=start_ids
)

# 6. Display dataset information
print("MLP TRAINING DATASET")
print("--------------------")
print("Number of cities:", n)
print("Number of training samples:", len(X))
print("Input feature shape:", X.shape)
print("Output label shape:", y.shape)
print("Number of input features:", X.shape[1])
print("Number of output classes:", n)

print("\nDataset saved successfully!")
print("File: mlp_training_data.npz")
