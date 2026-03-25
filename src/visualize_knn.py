import matplotlib.pyplot as plt
import numpy as np

def visualize_knn(X_train, Y_train, test_point, neighbors_idx):
    plt.figure()

    for label in Y_train.unique():
        subset = X_train[Y_train == label]
        plt.scatter(
            subset["Huge_score"],
            subset["Smile_score"],
            label=label
        )

    plt.scatter(
        test_point["Huge_score"],
        test_point["Smile_score"],
        marker = "*",
        s = 300,
        label = "Test Sample"
    )

    neighbors = X_train.iloc[neighbors_idx]

    plt.scatter(
        neighbors["Huge_score"],
        neighbors["Smile_score"],
        s=350,
        facecolors="none",
        edgecolors="black",
        linewidths=2
    )

    plt.xlabel("Huge_score")
    plt.ylabel("Smile_score")
    plt.title("KNN Neighbor Visualization")

    plt.legend()
    plt.show()

