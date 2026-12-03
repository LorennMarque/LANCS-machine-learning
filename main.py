# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# Import my models & tools
from src.mlp import MLP

# Variables + decisions
MY_STUDENT_ID = 40278603
ROOT = Path(__file__).resolve().parent
FIGURES_DIR = ROOT / "figures"


def save_curves(model, filename):
    FIGURES_DIR.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(model.train_loss, label="train")
    axes[0].plot(model.val_loss, label="validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(model.train_accuracy, label="train")
    axes[1].plot(model.val_accuracy, label="validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.savefig(FIGURES_DIR / filename)
    plt.close(fig)
    print(f"Saved {FIGURES_DIR / filename}")


def print_test(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print(accuracy_score(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))


def load_splits():
    # Load raw data. Path is based on this file, not on the folder you run from.
    if (ROOT / "covtype-10.csv").exists():
        csv_path = ROOT / "covtype-10.csv"
    else:
        csv_path = ROOT / "data" / "covtype-10.csv"

    data_raw = pd.read_csv(csv_path)

    # Select 5 types at random using my student id
    unique_cover_types_df = pd.DataFrame(data_raw['Cover_Type'].unique())
    selected_cover_types = unique_cover_types_df.sample(n=5, random_state=MY_STUDENT_ID)[0].tolist()

    # Filter only selected types
    data_selected_types_only = data_raw[data_raw['Cover_Type'].isin(selected_cover_types)]

    # Selecting 2500 samples of each class at random
    data_clean = data_selected_types_only.groupby("Cover_Type").sample(n=2500, random_state=MY_STUDENT_ID)

    # Store clean data to csv
    (ROOT / "data").mkdir(exist_ok=True)
    data_clean.to_csv(ROOT / "data" / "clean_covtype.csv")

    # My types are: [3, 5, 1, 6, 2]
    # 1 Spruce / fir (Cue: Traditional pine)
    # 2 Lodgepole Pine (Cue: Taller than traditional)
    # 3 Ponderosa Pine (Cue: Wider than traditional)
    # 5 Aspen (Cue: White wood, yellow leafs)
    # 6 Douglas Fir (Cue: Similar to traditional.)

    X = data_clean.drop(columns=["Cover_Type"])
    y = data_clean["Cover_Type"]

    # Train Test splits (80% - 20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=MY_STUDENT_ID
    )

    # Validation split from the training set. The test set stays untouched.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=0.2,
        random_state=MY_STUDENT_ID
    )

    # Feature standardization
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, X_val, X_test, y_train, y_val, y_test


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    # Task 1: Baseline MLP model
    print("Task 1: Baseline MLP model")
    baseline_mlp = MLP(
        loss_function="mse",
        hidden_layer_nodes=[2],
        activations=["sigmoid", "softmax"]
    )
    baseline_mlp.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="glorot"
    )
    save_curves(baseline_mlp, "baseline_loss_accuracy.png")
    print_test(baseline_mlp, X_test, y_test)

    # Task 2: Deep MLP model
    # Same architecture for every deep run. The ablation is batch normalization and weight decay.
    print("Task 2: Deep MLP model")
    deep_mlp_version_1 = MLP(
        loss_function="mse",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"]
    )
    deep_mlp_version_1.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="glorot",
        batch_size=16,
    )
    save_curves(deep_mlp_version_1, "deep_version_1_loss_accuracy.png")
    print_test(deep_mlp_version_1, X_test, y_test)

    # Batch size 16, no Batch normalization and no Weight decay
    print("Batch size 16, no Batch normalization and no Weight decay")
    deep_mlp_batch_16 = MLP(
        loss_function="mse",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"],
    )
    deep_mlp_batch_16.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="glorot",
        batch_size=16,
    )
    save_curves(deep_mlp_batch_16, "deep_no_wd_loss_accuracy.png")
    print_test(deep_mlp_batch_16, X_test, y_test)

    # Version 2 - Deep model with Batch normalization and no Weight decay
    print("Version 2 - Deep model with Batch normalization and no Weight decay")
    deep_mlp_version_2 = MLP(
        loss_function="mse",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"],
    )
    deep_mlp_version_2.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="glorot",
        batch_size=16,
        batch_normalization=True,
    )
    save_curves(deep_mlp_version_2, "deep_version_2_loss_accuracy.png")
    print_test(deep_mlp_version_2, X_test, y_test)

    # Version 3 - Deep model with Weight decay
    print("Version 3 - Deep model with Weight decay")
    deep_mlp_version_3 = MLP(
        loss_function="mse",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"],
    )
    deep_mlp_version_3.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="glorot",
        batch_size=16,
        weight_decay=0.001,
    )
    save_curves(deep_mlp_version_3, "deep_version_3_loss_accuracy.png")
    print_test(deep_mlp_version_3, X_test, y_test)

    # Version 4 - Deep model with Weight decay and batch normalization
    print("Version 4 - Deep model with Weight decay and batch normalization")
    deep_mlp_version_4 = MLP(
        loss_function="mse",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"],
    )
    deep_mlp_version_4.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="glorot",
        batch_size=16,
        batch_normalization=True,
        weight_decay=0.001,
    )
    save_curves(deep_mlp_version_4, "deep_version_4_loss_accuracy.png")
    print_test(deep_mlp_version_4, X_test, y_test)

    # Same deep model. Weight decay 0.00001, the value selected by the grid search.
    print("Weight decay 0.00001, no batch normalization")
    deep_wd_00001 = MLP(
        loss_function="mse",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"],
    )
    deep_wd_00001.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="glorot",
        batch_size=16,
        weight_decay=0.00001,
    )
    save_curves(deep_wd_00001, "deep_wd_00001_loss_accuracy.png")
    print_test(deep_wd_00001, X_test, y_test)

    print("Weight decay 0.00001 and batch normalization")
    deep_bn_wd_00001 = MLP(
        loss_function="mse",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"],
    )
    deep_bn_wd_00001.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="glorot",
        batch_size=16,
        batch_normalization=True,
        weight_decay=0.00001,
    )
    save_curves(deep_bn_wd_00001, "deep_bn_wd_00001_loss_accuracy.png")
    print_test(deep_bn_wd_00001, X_test, y_test)

    # Same deep model. Cross-entropy instead of mean squared error.
    print("Cross-entropy, learning rate 0.5")
    deep_ce_05 = MLP(
        loss_function="cross_entropy",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"],
    )
    deep_ce_05.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="glorot",
        batch_size=16,
    )
    save_curves(deep_ce_05, "deep_cross_entropy_loss_accuracy.png")
    print_test(deep_ce_05, X_test, y_test)

    print("Cross-entropy, learning rate 0.1")
    deep_ce_01 = MLP(
        loss_function="cross_entropy",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"],
    )
    deep_ce_01.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.1,
        max_iter=150,
        initialization="glorot",
        batch_size=16,
    )
    save_curves(deep_ce_01, "deep_cross_entropy_lr0.1_loss_accuracy.png")
    print_test(deep_ce_01, X_test, y_test)

    # Same deep model. He initialization instead of Glorot.
    print("He initialization")
    deep_he = MLP(
        loss_function="mse",
        hidden_layer_nodes=[64, 32, 16],
        activations=["relu", "relu", "relu", "softmax"],
    )
    deep_he.train(
        x=X_train,
        Y=y_train,
        x_val=X_val,
        Y_val=y_val,
        learning_rate=0.5,
        max_iter=150,
        initialization="he",
        batch_size=16,
    )
    save_curves(deep_he, "deep_he_loss_accuracy.png")
    print_test(deep_he, X_test, y_test)

    glorot_test = accuracy_score(y_test, deep_mlp_version_1.predict(X_test))
    ce_05_test = accuracy_score(y_test, deep_ce_05.predict(X_test))
    ce_01_test = accuracy_score(y_test, deep_ce_01.predict(X_test))
    he_test = accuracy_score(y_test, deep_he.predict(X_test))

    print()
    print("Model\tLearning rate\tTest accuracy")
    print(f"Deep MLP, mean squared error\t0.5\t{glorot_test:.4f}")
    print(f"Same model, cross-entropy\t0.5\t{ce_05_test:.4f}")
    print(f"Same model, cross-entropy\t0.1\t{ce_01_test:.4f}")

    print()
    print("Initialization\tFinal train acc\tFinal val acc\tTest acc")
    print(
        f"Glorot\t{deep_mlp_version_1.train_accuracy[-1]:.4f}\t"
        f"{deep_mlp_version_1.val_accuracy[-1]:.4f}\t{glorot_test:.4f}"
    )
    print(
        f"He\t{deep_he.train_accuracy[-1]:.4f}\t"
        f"{deep_he.val_accuracy[-1]:.4f}\t{he_test:.4f}"
    )


if __name__ == "__main__":
    main()
