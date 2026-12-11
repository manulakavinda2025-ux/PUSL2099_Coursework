# PUSL2099 Coursework – TSP Optimization Using Machine Learning

## Project Overview

This project focuses on solving the Travelling Salesman Problem (TSP) using optimization algorithms and a Multi-Layer Perceptron (MLP) neural network.

The project explores dataset preparation, route optimization, neural network training, and optimizer performance comparison.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- VS Code

## Dataset Information

- Number of cities: 100
- Distance matrix: 100 × 100
- Missing values: 0
- Symmetric matrix: Yes
- Diagonal values: 0
- Maximum distance: 126.8

## Project Implementation

### 1. Dataset Validation

- Loaded the TSP distance matrix.
- Checked missing values.
- Verified matrix symmetry.
- Checked diagonal values.

### 2. TSP Solver

- Implemented the Nearest Neighbour algorithm.
- Generated a possible route through all cities.
- Calculated the total route distance.

**Final Route Distance:** 991.46

### 3. Machine Learning Data Preparation

- Total samples: 9,900
- Features: 300
- Classes: 100

### 4. MLP Model

- Implemented a Multi-Layer Perceptron.
- Tested forward propagation.
- Tested loss calculation.
- Verified gradient calculations.

### 5. Optimizer Comparison

Five optimization algorithms were evaluated over 100 epochs.

| Optimizer | Test Accuracy |
|---|---:|
| SGD | 23.79% |
| Momentum | 91.16% |
| Adam | 97.83% |
| RMSprop | 97.63% |
| AdaGrad | 84.19% |

**Best Performing Optimizer:** Adam (97.83% test accuracy).

### 6. Visualization

The following graphs were generated:

- accuracy_vs_epochs.png
- loss_vs_epochs.png

## Project Structure

```text
PUSL2099_Coursework/
├── check_dataset.py
├── tsp_solver.py
├── tsp_route.txt
├── prepare_training_data.py
├── mlp_training_data.npz
├── mlp_model.py
├── train_optimizers.py
├── accuracy_vs_epochs.png
├── loss_vs_epochs.png
└── README.md
```

## How to Run

### 1. Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open Project Folder

```bash
cd PUSL2099_Coursework
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn torch
```

### 6. Run Python Scripts

Run the Python scripts in the correct order according to their dependencies.

## Conclusion

This project demonstrates the application of optimization techniques and machine learning to the Travelling Salesman Problem.

The optimizer comparison shows that Adam achieved the highest test accuracy among the five tested optimizers.

## Academic Information

- **Module:** PUSL2099
- **Academic Year:** 2026/2027
- **Project:** Coursework
