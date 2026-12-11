
import pandas as pd
import numpy as np

# Load dataset
file_path = "tsp_data_100_distance_matrix (1).csv"
df = pd.read_csv(file_path, index_col=0)

distance = df.to_numpy(dtype=float)
cities = df.index.tolist()

n = len(cities)

# Nearest Neighbour Algorithm
start_city = 0
current_city = start_city

unvisited = set(range(n))
unvisited.remove(start_city)

route = [start_city]

while unvisited:
    next_city = min(
        unvisited,
        key=lambda city: distance[current_city, city]
    )

    route.append(next_city)
    unvisited.remove(next_city)
    current_city = next_city

# Return to starting city
route.append(start_city)

# Calculate total distance
total_distance = sum(
    distance[route[i], route[i + 1]]
    for i in range(len(route) - 1)
)

# Display results
print("TSP SOLUTION")
print("------------")
print("Number of cities:", n)
print("Route:", [cities[i] for i in route])
print("Total distance:", round(total_distance, 2))

# Save route
with open("tsp_route.txt", "w") as f:
    f.write("TSP ROUTE\n")
    f.write(str([cities[i] for i in route]))
    f.write("\nTotal distance: " + str(total_distance))

print("\nTSP SOLUTION COMPLETED!")
print("Route saved to tsp_route.txt")
