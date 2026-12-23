import json
import matplotlib.pyplot as plt

# Load training history
with open("outputs/training_history.json", "r") as file:
    history = json.load(file)

epochs = range(1, len(history["accuracy"]) + 1)

# 1. Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(epochs, history["accuracy"], marker="o", label="Training Accuracy")
plt.plot(epochs, history["val_accuracy"], marker="o", label="Validation Accuracy")

plt.title("CNN Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("outputs/accuracy_graph.png")
plt.show()

# 2. Loss graph
plt.figure(figsize=(8, 5))

plt.plot(epochs, history["loss"], marker="o", label="Training Loss")
plt.plot(epochs, history["val_loss"], marker="o", label="Validation Loss")

plt.title("CNN Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig("outputs/loss_graph.png")
plt.show()

print("Graphs generated successfully!")