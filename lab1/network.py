import numpy as np

class TwoLayerNet:
    """X -> Linear(4,8) -> ReLU -> Linear(8,3), computations in float64."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / 4.0), size=(4, 8))
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / (8.0 + 3.0)), size=(8, 3))
        self.b1 = np.zeros(8, dtype=np.float64)
        self.b2 = np.zeros(3, dtype=np.float64)

    def forward(self, X):
        Z1 = X @ self.W1 + self.b1
        H = np.maximum(Z1, 0.0)
        logits = H @ self.W2 + self.b2

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_probs = shifted - np.log(
            np.sum(np.exp(shifted), axis=1, keepdims=True)
        )
        self.cache = (X, Z1, H, log_probs)
        return logits, log_probs

    def loss(self, X, y):
        _, log_probs = self.forward(X)
        return -np.mean(log_probs[np.arange(len(y)), y])

    def backward(self, y, omit_batch_division=False):
        X, Z1, H, log_probs = self.cache
        n = len(y)

        probs = np.exp(log_probs)
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        if not omit_batch_division:
            dlogits /= n

        dW2 = H.T @ dlogits
        db2 = np.sum(dlogits, axis=0)

        dH = dlogits @ self.W2.T
        dZ1 = dH * (Z1 > 0.0)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def loss_and_gradients(self, X, y, omit_batch_division=False):
        loss = self.loss(X, y)
        grads = self.backward(y, omit_batch_division=omit_batch_division)
        return loss, grads
