
import numpy as np
import pandas as pd
import time

from mlp_model import MLP


# Load training data
data = np.load("mlp_training_data.npz")

X = data["X"]
y = data["y"]
start_ids = data["start_ids"]

# Split by starting city to avoid mixing route examples
train_mask = start_ids < 80
test_mask = start_ids >= 80

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]


# Optimizer implementation
class Optimizer:

    def __init__(self, name, parameters):

        self.name = name
        self.parameters = parameters
        self.state = {}

        for key, value in parameters.items():
            self.state[key] = np.zeros_like(value)

        self.v = {}
        self.s = {}

        for key, value in parameters.items():
            self.v[key] = np.zeros_like(value)
            self.s[key] = np.zeros_like(value)

        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

    def update(self, gradients, lr, t):

        for key in self.parameters:

            g = gradients[key]

            if self.name == "SGD":
                update = g

            elif self.name == "Momentum":
                self.v[key] = 0.9 * self.v[key] + g
                update = self.v[key]

            elif self.name == "Adam":
                self.v[key] = (
                    self.beta1 * self.v[key]
                    + (1 - self.beta1) * g
                )

                self.s[key] = (
                    self.beta2 * self.s[key]
                    + (1 - self.beta2) * (g ** 2)
                )

                m_hat = self.v[key] / (1 - self.beta1 ** t)
                v_hat = self.s[key] / (1 - self.beta2 ** t)

                update = m_hat / (np.sqrt(v_hat) + self.epsilon)

            elif self.name == "RMSprop":
                self.s[key] = (
                    0.99 * self.s[key] + 0.01 * (g ** 2)
                )

                update = g / (
                    np.sqrt(self.s[key]) + self.epsilon
                )

            elif self.name == "AdaGrad":
                self.s[key] += g ** 2

                update = g / (
                    np.sqrt(self.s[key]) + self.epsilon
                )

            self.parameters[key] -= lr * update


# Model parameter helpers
def get_parameters(model):

    return {
        "W1": model.W1,
        "b1": model.b1,
        "W2": model.W2,
        "b2": model.b2
    }


def set_parameters(model, params):

    model.W1 = params["W1"]
    model.b1 = params["b1"]
    model.W2 = params["W2"]
    model.b2 = params["b2"]


# Evaluation
def evaluate(model, X, y):

    predictions = model.forward(X)

    loss = model.loss(y)

    accuracy = np.mean(
        np.argmax(predictions, axis=1) == y
    ) * 100

    return loss, accuracy


# Training settings
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001

optimizer_names = [
    "SGD",
    "Momentum",
    "Adam",
    "RMSprop",
    "AdaGrad"
]

results = []


# Train each optimizer
for optimizer_name in optimizer_names:

    print("\nTraining:", optimizer_name)

    # Same initial weights for fair comparison
    model = MLP()
    parameters = get_parameters(model)

    optimizer = Optimizer(
        optimizer_name,
        parameters
    )

    history_loss = []
    history_accuracy = []
    history_time = []

    step = 0

    for epoch in range(EPOCHS):

        start_time = time.time()

        # Same shuffle seed for each optimizer
        rng = np.random.default_rng(1000 + epoch)
        indices = rng.permutation(len(X_train))

        total_loss = 0
        total_samples = 0

        for start in range(0, len(indices), BATCH_SIZE):

            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            batch_X = X_train[batch_indices]
            batch_y = y_train[batch_indices]

            predictions = model.forward(batch_X)

            batch_loss = model.loss(batch_y)

            gradients = model.backward(batch_X, batch_y)

            step += 1

            optimizer.update(
                gradients,
                LEARNING_RATE,
                step
            )

            total_loss += batch_loss * len(batch_X)
            total_samples += len(batch_X)

        epoch_loss = total_loss / total_samples

        test_loss, test_accuracy = evaluate(
            model, X_test, y_test
        )

        epoch_time = time.time() - start_time

        history_loss.append(epoch_loss)
        history_accuracy.append(test_accuracy)
        history_time.append(epoch_time)

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {epoch_loss:.4f} | "
                f"Test Accuracy: {test_accuracy:.2f}%"
            )

    results.append({
        "Optimizer": optimizer_name,
        "Final Training Loss": history_loss[-1],
        "Final Test Loss": test_loss,
        "Final Test Accuracy": history_accuracy[-1],
        "Average Time Per Epoch": np.mean(history_time)
    })

    # Save individual history
    np.savez(
        f"{optimizer_name}_history.npz",
        loss=history_loss,
        accuracy=history_accuracy,
        time=history_time
    )


# Save comparison table
results_df = pd.DataFrame(results)

results_df.to_csv(
    "optimizer_comparison.csv",
    index=False
)

print("\nOPTIMIZER COMPARISON")
print("--------------------")
print(results_df.to_string(index=False))

print("\nALL OPTIMIZERS COMPLETED!")
