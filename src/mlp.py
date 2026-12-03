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
    "mse": {"f": mse_loss, "df": derivative_mse_loss},
    "cross_entropy": {"f": cross_entropy_loss, "df": derivative_cross_entropy_loss}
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

        # batch norm model parameters
        self.bn_betas = None
        self.bn_gammas = None
        self.bn_means = None
        self.bn_variances = None
        self.batch_normalization = None


    def train(
        self, x, Y,
        learning_rate=0.5,
        max_iter = 30,
        initialization = "glorot",
        batch_size = 1,
        batch_normalization = False,
        bn_momentum = 0.9,
        weight_decay = 0,
        x_val = None,
        Y_val = None,
        ):
        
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

        bn_gammas = [] # For batch norm
        bn_betas = [] # For batch norm
        bn_means = []
        bn_variances = []

        # Fill with initialiced matrix weights

        for n in range(0, (len(layer_nodes) - 1)):
            n_neurons = layer_nodes[n+1]
            # Create the weight matrix for corresponding layers
        

            # Weight mat shape: amount of layer nodes x amount of next layer nodes
            weight_mat = np.zeros((layer_nodes[n], n_neurons))

            # initialize values
            for row_index in range(weight_mat.shape[0]):
                for col_index in range(weight_mat.shape[1]):
                    # Update each cell with initialization func.
                    weight_mat[row_index, col_index] = initialization(layer_nodes[n], layer_nodes[n+1])
                    
            weights.append(weight_mat)
            biases.append(np.zeros(n_neurons)) # create list of biases for each layer except first.

            if batch_normalization and batch_size > 1 and n < len(layer_nodes) - 2: # if bn enabled and is not output layer
                # initialize parametrs for batch norm
                bn_gammas.append(np.ones(n_neurons))
                bn_betas.append(np.zeros(n_neurons))
                bn_means.append(np.zeros(n_neurons))
                bn_variances.append(np.ones(n_neurons))

        # =========================================================================

        # GENERALIZE FOWARD PASS

        # =========================================================================

        # One value per epoch, so the notebook can plot the curves
        self.train_loss = []
        self.val_loss = []
        self.train_accuracy = []
        self.val_accuracy = []

        for epoch in range(0, max_iter):
            print(f"Epoch: {epoch + 1} / {max_iter}") 
            epoch_loss = 0.0


            # For each row, does linear combination to next layer (foward pass)

            #############################
            ### BATCHES HERE
            #

            # Shufle data to prevent secuential dependence or similar problems
            indices = np.random.permutation(len(x))
            x_shuffled = np.asarray(x)[indices]
            Y_shuffled = np.asarray(Y)[indices]

            # Slice shuffled data to make N batches 
            for start in range(0, len(x_shuffled), batch_size):
                end = start + batch_size

                x_batch = x_shuffled[start:end]
                y_batch = Y_shuffled[start:end]

            ###############################

                Z = [] # for intermediate z values
                V = [x_batch] # for intermediate v values

                BN_Z = []
                BN_VARIANCES = []

                v = x_batch # previous layer

                for i, weight_mat in enumerate(weights):

                    # Select acording activation function (layer and dict)
                    activation_func = ACTIVATIONS[self.activations[i]]['f']

                    z = v @ weight_mat + biases[i]

                    # If batch normalization is enabled..
                    if batch_normalization and batch_size > 1 and i < (len(weights) - 1):

                        batch_mean = np.mean(z, axis=0)
                        batch_variance = np.var(z, axis=0)

                        BN_VARIANCES.append(batch_variance)

                        norm_z = (z - batch_mean) / np.sqrt(batch_variance + 10e-5)

                        BN_Z.append(norm_z)

                        z = (norm_z * bn_gammas[i]) + bn_betas[i]

                        bn_means[i] = bn_momentum * bn_means[i] + (1 - bn_momentum) * batch_mean
                        bn_variances[i] = bn_momentum * bn_variances[i] + (1 - bn_momentum) * batch_variance

                    v = activation_func(z)

                    Z.append(z)
                    V.append(v)

                y_pred = V[-1] # last value is our prediction

        # =========================================================================

        # CALCULATE LOSS

        # =========================================================================

                # One row per sample: 1 in the true class column, 0 elsewhere.
                labels = np.asarray(y_batch)
                class_to_index = {label: i for i, label in enumerate(output_values)}
                y_act_vector = np.zeros((labels.shape[0], len(output_values)))
                y_act_vector[np.arange(labels.shape[0]), [class_to_index[label] for label in labels]] = 1

                loss_function = self.loss_function['f']

                loss = loss_function(y_act_vector, y_pred)
                epoch_loss += loss * len(x_batch)

        # =========================================================================

        # GENERALIZE BACKPROPAGATION

        # =========================================================================

                loss_derivative_func = self.loss_function['df']

                loss_derivative = loss_derivative_func(y_act_vector, V[-1])

                weight_gradients = [None] * len(weights) # initialize empty
                bias_gradients = [None] * len(biases)

                # for batch norm
                gamma_gradients = [None] * len(bn_gammas)
                beta_gradients = [None] * len(bn_betas)

                gradient = loss_derivative

                for i in reversed(range(len(weights))):

                    df_activation_func = ACTIVATIONS[self.activations[i]]['df']
                    activation_derivative = df_activation_func(Z[i])

                    # A Jacobian has one extra dimension than the gradient.
                    # Softmax: (classes, classes) or (batch, classes, classes).
                    # Sigmoid, tanh, ReLU and SiLU stay the same shape as Z and multiply elementwise.
                    if np.ndim(activation_derivative) == np.ndim(gradient) + 1:
                        if np.ndim(gradient) == 1:
                            delta = activation_derivative.T @ gradient
                        else:
                            delta = np.einsum("bij,bj->bi", activation_derivative, gradient)
                    else:
                        delta = gradient * activation_derivative

                    if batch_normalization and batch_size > 1 and i < len(weights) - 1:

                        norm_z = BN_Z[i]
                        batch_variance = BN_VARIANCES[i]

                        # Calculate gamma and beta gradients
                        gamma_gradients[i] = np.sum(delta * norm_z, axis=0)
                        beta_gradients[i] = np.sum(delta, axis=0)

                        # Backpropagate through scaling
                        norm_gradient = delta * bn_gammas[i]

                        # Backpropagate through normalization
                        delta = (
                            norm_gradient
                            - np.mean(norm_gradient, axis=0)
                            - norm_z * np.mean(norm_gradient * norm_z, axis=0)
                        ) / np.sqrt(batch_variance + 10e-5)

                    # Calculate gradients
                    weight_gradient = V[i].T @ delta
                    weight_gradients[i] = weight_gradient
                    bias_gradients[i] = np.sum(delta, axis = 0)


                    next_gradient = delta @ weights[i].T
                    
                    gradient = next_gradient

                for i in range(len(weights)):
                    weights[i] -= learning_rate * (weight_gradients[i] + weight_decay * weights[i])
                    biases[i] -= learning_rate * bias_gradients[i]

                if batch_normalization and batch_size > 1:
                    for i in range(len(bn_gammas)):
                        bn_gammas[i] -= learning_rate * gamma_gradients[i]
                        bn_betas[i] -= learning_rate * beta_gradients[i]

        # =======================================================================================
            average_epoch_loss = epoch_loss / len(x)
            self.train_loss.append(average_epoch_loss)

            # Store the weights from this epoch so the foward pass uses them
            self.weights = weights
            self.biases = biases
            self.bn_betas = bn_betas
            self.bn_gammas = bn_gammas
            self.bn_means = bn_means
            self.bn_variances = bn_variances
            self.batch_normalization = batch_normalization and batch_size > 1

            # Accuracy on the training rows, after this epoch's updates
            train_pred = self.predict(x)
            train_accuracy = np.mean(train_pred == np.asarray(Y))
            self.train_accuracy.append(train_accuracy)

            # Validation does a foward pass only. No weight update.
            if x_val is not None and Y_val is not None:
                val_output = self.forward_pass(x_val)

                val_labels = np.asarray(Y_val)
                val_vector = np.zeros((val_labels.shape[0], len(output_values)))
                val_vector[np.arange(val_labels.shape[0]), [class_to_index[label] for label in val_labels]] = 1

                val_loss = loss_function(val_vector, val_output)
                self.val_loss.append(val_loss)

                val_pred = np.array(output_values)[np.argmax(val_output, axis=1)]
                val_accuracy = np.mean(val_pred == val_labels)
                self.val_accuracy.append(val_accuracy)

                print(
                    f"Epoch: {epoch + 1} / {max_iter} | "
                    f"loss: {average_epoch_loss:.6f} | "
                    f"val loss: {val_loss:.6f} | "
                    f"acc: {train_accuracy:.4f} | "
                    f"val acc: {val_accuracy:.4f}"
                )
            else:
                print(
                    f"Epoch: {epoch + 1} / {max_iter} | "
                    f"loss: {average_epoch_loss:.6f} | "
                    f"acc: {train_accuracy:.4f}"
                )

        # =======================================================================================

        # Store weigthts when its over
        self.weights = weights
        self.biases = biases

        # Batch norm 
        self.bn_betas = bn_betas
        self.bn_gammas = bn_gammas
        self.bn_means = bn_means
        self.bn_variances = bn_variances
        self.batch_normalization = batch_normalization


    def forward_pass(self, x):
        # Same foward pass as predict, but returns the activated values
        v = np.asarray(x)

        for i, weight in enumerate(self.weights):
            activation_func = ACTIVATIONS[self.activations[i]]['f']

            z = v @ weight + self.biases[i]

            if self.batch_normalization and (i < len(self.weights) - 1):

                z_norm = (z - self.bn_means[i]) / np.sqrt(self.bn_variances[i] + 10e-5)

                z = (z_norm * self.bn_gammas[i]) + self.bn_betas[i]

            v = activation_func(z)

        return v


    def predict(self, x):
        v = self.forward_pass(x)

        indices = np.argmax(v, axis=1)

        return np.array(self.output_values)[indices]