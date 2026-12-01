# Report


NEXT STEPS:


===================================================================================================

* Matrix notation for better generalization. Target ex: "layer_nodes = [54, 16, 8, 4, 5]"

i.e

layer_nodes = [
    n_input_nodes,
    *self.hidden_layer_nodes,
    len(output_values)
]

Your data structure becomes:

self.weights = [
    W0,  # Shape (54, 16)
    W1,  # Shape (16, 8)
    W2,  # Shape (8, 4)
    W3   # Shape (4, 5)
]

Generalize forward propagation
Instead of storing individual variables such as z, v and z_2, store them in lists:

logits = []
activations = []

Your current MLP has no bias parameters. I would introduce:

self.weights = None
self.biases = None
self.output_values = None

===================================================================================================

* Also dictionary with activations and derivatives to reduce input parameters, also initilization

====================================================================================================

* Implementar early stopping