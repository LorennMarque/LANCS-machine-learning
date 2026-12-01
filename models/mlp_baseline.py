import numpy as np
from src.initiations import *
from src.activations import *

# MLP class

class MLP:
    # For this MLP i followed the steps in Wk3-Lab instructions pdf
    def __init__(
        self,
        loss_function,
        df_loss_function,
        hidden_layer_nodes,
        output_activation=relu,
        df_output_activation=derivative_relu,
        hidden_activation=relu,
        df_hidden_activation=derivative_relu
    ):
        # Loss function
        self.loss_function = loss_function
        self.df_loss_function = df_loss_function

        # Network architecture
        self.hidden_layer_nodes = hidden_layer_nodes

        # Hidden layer activation
        self.hidden_activation = hidden_activation
        self.df_hidden_activation = df_hidden_activation

        # Output layer activation
        self.output_activation = output_activation
        self.df_output_activation = df_output_activation

        # Model parameters
        self.weights = None
        self.output_values = None

    def train(self, x, Y, learning_rate=0.5, max_iter = 30, initialization = glorot_init):
        # NOTE: This only work for a single hidden layer ===============

        # Initialize the training by specifying:
        # a. The number of input features from training data
        n_input_nodes = x.shape[1] # Input nodes / features

        # b. The number of nodes for the hidden layer
        # self.hidden_layer_nodes
        # As a list. i.e: [2,5] would mean first hidden layer 2 nodes, second 5

        # c. The number of outputs (From Y values)
        output_values = Y.unique().tolist()
        self.output_values = Y.unique().tolist()
        print(f"Output values: {output_values}")


        # d. The learning rate (parameter with 0.5 by default)
        # e. Number of iterations (parameter with 30 by default)

        # f. The set of weigths going from input layer.
            # Matrix m x n
            # number of input nodes x number of hidden nodes (first layer)
        n_hidden = self.hidden_layer_nodes[0]

        weights_input2hidden = np.zeros((n_input_nodes, n_hidden))

        np.random.seed(40278603) # My student ID

        for row in range(n_input_nodes):
            for col in range(n_hidden):
                weights_input2hidden[row, col] = initialization(n_input_nodes, n_hidden)

        # g. The set of weights going from hidden to output layer
        weights_hidden2output = np.zeros((n_hidden, len(output_values)))

        for row in range(n_hidden):
            for col in range(len(output_values)):
                weights_hidden2output[row, col] = initialization(n_hidden, len(output_values))

        # LOOP START ==========================================================
        for epoch in range(0, max_iter):
            print(f"Epoch: {epoch}")

        # a. Foward propagation
            for row, y_act in zip(x, Y):
                z = row @ weights_input2hidden

                v = self.hidden_activation(z)

                z_2 = v @ weights_hidden2output

                y_pred = self.output_activation(z_2)

            # b. Calculate the loss
                # y_act_vector = [1,0] if y_act else [0,1] # Etiqueta 0 se vuelve [1, 0] y 1 se vuelve [0,1]
                y_act_vector = np.zeros(len(output_values)) # <- AI refactoring
                y_act_vector[output_values.index(y_act)] = 1


                loss = self.loss_function(y_act_vector, y_pred)
                # print(f"Loss {loss}")

            # Backpropagate the error
                loss_derivative = self.df_loss_function(y_act_vector, y_pred)
                activation_derivative = self.df_output_activation(z_2)



                # =========================================================
                # Sigmoid/ReLU return one derivative per output (elementwise).
                # Softmax returns a Jacobian matrix, so the upstream gradient
                # is multiplied by that matrix instead.
                if np.ndim(activation_derivative) == 2:
                    delta = activation_derivative @ loss_derivative
                else:
                    delta = loss_derivative * activation_derivative
                # =========================================================

                output_layer_gradients = np.outer(v, delta)
                hidden_layer_gradients = np.outer(row, (weights_hidden2output @ delta) * self.df_hidden_activation(z))

                weights_hidden2output -= learning_rate * output_layer_gradients
                weights_input2hidden -= learning_rate * hidden_layer_gradients

        # Store weigthts when its over
        self.weights = [weights_input2hidden,weights_hidden2output]


    def predict(self, x):
        y_pred = 0

        weights_input2hidden, weights_hidden2output = self.weights

        # Hidden Layer
        z = x @ weights_input2hidden
        v = self.hidden_activation(z)

        # Hidden to output layer
        z_2 = v @ weights_hidden2output
        y_pred = self.output_activation(z_2)

        print("z:", np.std(z, axis=0))
        print("v:", np.std(v, axis=0))
        print("z_2:", np.std(z_2, axis=0))
        print("y_pred:", np.std(y_pred, axis=0))

        indices = np.argmax(y_pred, axis=1)
        return np.array(self.output_values)[indices]
