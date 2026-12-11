
import numpy as np
import matplotlib.pyplot as plt

optimizers = [
    "SGD",
    "Momentum",
    "Adam",
    "RMSprop",
    "AdaGrad"
]

# Graph 1: Loss vs Epochs
plt.figure(figsize=(10, 6))

for name in optimizers:
    data = np.load(f"{name}_history.npz")
    loss = data["loss"]

    epochs = range(1, len(loss) + 1)

    plt.plot(epochs, loss, label=name)

plt.title("Loss vs Epochs")
plt.xlabel("Epochs")
plt.ylabel("Training Loss")
plt.legend()
plt.grid(True)
plt.savefig("loss_vs_epochs.png", dpi=300)
plt.show()


# Graph 2: Test Accuracy vs Epochs
plt.figure(figsize=(10, 6))

for name in optimizers:
    data = np.load(f"{name}_history.npz")
    accuracy = data["accuracy"]

    epochs = range(1, len(accuracy) + 1)

    plt.plot(epochs, accuracy, label=name)

plt.title("Test Accuracy vs Epochs")
plt.xlabel("Epochs")
plt.ylabel("Test Accuracy (%)")
plt.legend()
plt.grid(True)
plt.savefig("accuracy_vs_epochs.png", dpi=300)
plt.show()

print("GRAPHS CREATED SUCCESSFULLY!")
