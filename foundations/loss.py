import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        clipped_y_pred = np.clip(y_pred, 1e-7, 1-1e-7)

        ans = (-1/np.size(y_true)) * np.sum(((y_true * (np.log(clipped_y_pred))) + ((1 - y_true) * (np.log(1 - clipped_y_pred)))))
        return round(ans, 4)

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)

        clipped_y_pred = np.clip(y_pred, 1e-7, 1-1e-7)

        ans = (-1/len(y_true)) * np.sum(y_true * np.log(clipped_y_pred))


        return round(ans, 4)

        pass
