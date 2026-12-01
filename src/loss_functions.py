import numpy as np

# LOSS FUNCTIONS #####################################################
def mse_loss(y, y_pred):
    return np.mean((y-y_pred)**2)

def derivative_mse_loss(y, y_pred):
    return (2 / y_pred.size) * (y_pred - y)