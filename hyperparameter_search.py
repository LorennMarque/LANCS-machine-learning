# Grid search. Same split as main.py, 50 epochs, Glorot, MSE and softmax.
# Batch normalization stays off. The score is the validation accuracy after the last epoch.
# 4 layouts x 2 activations x 3 learning rates x 3 batch sizes x 3 decays = 216.

import io
from contextlib import redirect_stdout

from sklearn.metrics import accuracy_score, confusion_matrix

from src.mlp import MLP
from main import load_splits


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    hidden_layer_options = [[8, 8, 8], [16, 16, 16], [32, 16, 8], [64, 32, 16]]
    learning_rates = [0.01, 0.1, 0.5]
    batch_sizes = [16, 32, 64]
    weight_decays = [0.00001, 0.0001, 0.001]
    hidden_activations = ["sigmoid", "relu"]

    best_model = None
    best_val_accuracy = -1
    best_settings = None

    for hidden_layer_nodes in hidden_layer_options:
        for learning_rate in learning_rates:
            for batch_size in batch_sizes:
                for weight_decay in weight_decays:
                    for hidden_activation in hidden_activations:
                        model = MLP(
                            loss_function="mse",
                            hidden_layer_nodes=hidden_layer_nodes,
                            activations=[hidden_activation, hidden_activation, hidden_activation, "softmax"],
                        )

                        try:
                            with redirect_stdout(io.StringIO()):
                                model.train(
                                    x=X_train,
                                    Y=y_train,
                                    x_val=X_val,
                                    Y_val=y_val,
                                    learning_rate=learning_rate,
                                    max_iter=50,
                                    initialization="glorot",
                                    batch_size=batch_size,
                                    weight_decay=weight_decay,
                                )
                        except Exception as error:
                            print(hidden_layer_nodes, hidden_activation, learning_rate, batch_size, weight_decay, "failed", error)
                            continue

                        val_accuracy = model.val_accuracy[-1]
                        val_loss = model.val_loss[-1]

                        print(
                            f"{str(hidden_layer_nodes):16} {hidden_activation:8} "
                            f"lr={learning_rate:<5} batch={batch_size:<3} decay={weight_decay:<8} "
                            f"val_acc={val_accuracy:.4f} val_loss={val_loss:.6f}"
                        )

                        row = {
                            "hidden_layer_nodes": hidden_layer_nodes,
                            "hidden_activation": hidden_activation,
                            "learning_rate": learning_rate,
                            "batch_size": batch_size,
                            "weight_decay": weight_decay,
                            "val_accuracy": val_accuracy,
                            "val_loss": val_loss,
                        }

                        if val_accuracy > best_val_accuracy:
                            best_val_accuracy = val_accuracy
                            best_model = model
                            best_settings = row

    print("Best validation accuracy")
    print(best_settings)

    y_pred_search = best_model.predict(X_test)
    print(accuracy_score(y_test, y_pred_search))
    print(confusion_matrix(y_test, y_pred_search))


if __name__ == "__main__":
    main()
