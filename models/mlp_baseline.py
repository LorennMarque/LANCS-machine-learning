import numpy as np
from src.initiations import *
from src.activations import *
from src.loss_functions import *

# Function registry (To make better syntax when using my code)
ACTIVATIONS = {
    "relu":      {"f": relu, "df": derivative_relu},
    "sigmoid":   {"f": sigmoid, "df": derivative_sigmoid},
    "tanh":      {"f": tanh, "df": derivative_tanh},
    "silu":      {"f": silu, "df": derivative_silu},
    "softmax":   {"f": softmax, "df": derivative_softmax},
}

LOSS_FUNCTIONS = {
    "mse": {"f": mse_loss, "df": derivative_mse_loss}
}

INITIALIZATIONS = {
    "glorot": glorot_init,
    "he": he_init,
    "lecun": lecun_init
}

# Pending LOSS FUNCTION and initialization

# MLP class

class MLP:
    # For this MLP i followed the steps in Wk3-Lab instructions pdf
    def __init__(
        self,
        loss_function: str, 
        hidden_layer_nodes: list, # ex [2,4,6]
        activations: list # ex ["relu", "relu", "softmax"]
    ):
        # Loss function
        self.loss_function = LOSS_FUNCTIONS[loss_function]

        # Network architecture
        self.hidden_layer_nodes = hidden_layer_nodes

        # Activation (one per layer)
        self.activations = activations

        # Model parameters
        self.weights = None
        self.biases = None
        self.output_values = None

    def train(self, x, Y, learning_rate=0.5, max_iter = 30, initialization = "glorot", patience=5, tolerance = 1e-4):
        
        np.random.seed(40278603)

        initialization = INITIALIZATIONS[initialization]

        # Initialize the training by specifying:
        # a. The number of input features from training data
        # b. The number of nodes for the hidden layer
        # c. The number of outputs (From Y values)
        # d. The learning rate (parameter with 0.5 by default) (PARAMETER)
        # e. Number of iterations (parameter with 30 by default) (PARAMETER)

        n_input_nodes = x.shape[1]

        output_values = Y.unique().tolist()
        self.output_values = Y.unique().tolist()
        print(f"Output values: {output_values}")

        layer_nodes = [
            n_input_nodes,
            *self.hidden_layer_nodes,
            len(output_values)
        ]

        # =========================================================================

        # f. The set of weigths going from input layer.

        # =========================================================================

        # One matrix between layers. We got layers - 1 matrix totals

        weights = [] # list of matrixes
        biases = [] # list of list of biases (one per layer)

        # Fill with initialiced matrix weights

        for n in range(0, (len(layer_nodes) - 1)):
            # Create the weight matrix for corresponding layers

            # Weight mat shape: amount of layer nodes x amount of next layer nodes
            weight_mat = np.zeros((layer_nodes[n], layer_nodes[n+1]))

            # initialize values
            for row_index in range(weight_mat.shape[0]):
                for col_index in range(weight_mat.shape[1]):
                    # Update each cell with initialization func.
                    weight_mat[row_index, col_index] = initialization(layer_nodes[n], layer_nodes[n+1])
                    
            weights.append(weight_mat)
            biases.append(np.zeros(layer_nodes[n+1])) # create list of biases for each layer except first.
    

        # =========================================================================

        # GENERALIZE FOWARD PASS

        best_loss = np.inf
        epochs_without_improvement = 0

        # =========================================================================

        for epoch in range(0, max_iter):
            print(f"Epoch: {epoch + 1} / {max_iter}") 
            epoch_loss = 0.0


            # For each row, does linear combination to next layer (foward pass)

            for row, y_act in zip(x, Y):

                Z = [] # for intermediate z values
                V = [row] # for intermediate v values

                v = row # previous layer

                for i, weight_mat in enumerate(weights):

                    # Select acording activation function (layer and dict)
                    activation_func = ACTIVATIONS[self.activations[i]]['f']

                    z = v @ weight_mat + biases[i]
                    v = activation_func(z)

                    Z.append(z)
                    V.append(v)

                y_pred = V[-1] # last value is our prediction

        # =========================================================================

        # CALCULATE LOSS

        # =========================================================================

                # Get actual value as 1 and other outputs as 0
                y_act_vector = np.zeros(len(output_values))
                y_act_vector[output_values.index(y_act)] = 1

                loss_function = LOSS_FUNCTIONS['mse']['f']

                loss = loss_function(y_act_vector, y_pred)
                epoch_loss += loss

        # =========================================================================

        # GENERALIZE BACKPROPAGATION

        # =========================================================================

                loss_derivative_func = LOSS_FUNCTIONS['mse']['df']

                loss_derivative = loss_derivative_func(y_act_vector, V[-1])

                weight_gradients = [None] * len(weights) # initialize empty
                bias_gradients = [None] * len(biases)

                gradient = loss_derivative

                for i in reversed(range(len(weights))):

                    df_activation_func = ACTIVATIONS[self.activations[i]]['df']
                    activation_derivative = df_activation_func(Z[i])

                    # Calculate delta
                    if np.ndim(activation_derivative) == 2:
                        delta = activation_derivative.T @ gradient
                    else:
                        delta = gradient * activation_derivative

                    # Calculate gradients
                    weight_gradient = np.outer(V[i], delta) # outer activations , delta
                    weight_gradients[i] = weight_gradient
                    bias_gradients[i] = delta

                    next_gradient = weights[i] @ delta
                    gradient = next_gradient

                for i in range(len(weights)):
                    weights[i] -= learning_rate * weight_gradients[i] # update weights
                    biases[i] -= learning_rate * bias_gradients[i] # update biases

        # CALCULATE LOSS IMPROVEMENT FOR CONVERGENCE =============================================
            average_epoch_loss = epoch_loss / len(x)

            if best_loss == np.inf:
                loss_improvement = 0.0
            else:
                loss_improvement = best_loss - average_epoch_loss

            if best_loss == np.inf or loss_improvement > tolerance:
                best_loss = average_epoch_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            print(
                f"Epoch: {epoch + 1} / {max_iter} | "
                f"loss: {average_epoch_loss:.6f} | "
                f"improvement: {loss_improvement:.6f} | "
                f"patience: {epochs_without_improvement} / {patience}"
            )

            if epochs_without_improvement >= patience:
                print("Early stop: loss improvement stayed under tolerance.")
                break

        # =======================================================================================


        # Store weigthts when its over
        self.weights = weights
        self.biases = biases


    def predict(self, x):
        v = np.asarray(x)

        for i, weight in enumerate(self.weights):
            activation_func = ACTIVATIONS[self.activations[i]]['f']

            z = v @ weight + self.biases[i]
            v = activation_func(z)

        indices = np.argmax(v, axis=1)

        return np.array(self.output_values)[indices]
