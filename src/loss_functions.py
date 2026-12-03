import numpy as np

# LOSS FUNCTIONS #####################################################
def mse_loss(y, y_pred):
    return np.mean((y-y_pred)**2)

def derivative_mse_loss(y, y_pred):
    return (2 / y_pred.size) * (y_pred - y)

def cross_entropy_loss(y, y_pred):
    # Mean over samples of -sum(y log p). y is one-hot, y_pred is softmax.
    y = np.asarray(y)
    y_pred = np.clip(np.asarray(y_pred), 1e-12, 1.0)
    per_sample = -np.sum(y * np.log(y_pred), axis=-1)
    return np.mean(per_sample)

def derivative_cross_entropy_loss(y, y_pred):
    # dL/dp. The softmax Jacobian in the MLP turns this into (p - y) / batch.
    y = np.asarray(y)
    y_pred = np.clip(np.asarray(y_pred), 1e-12, 1.0)
    return -(y / y_pred) / y.shape[0]