from qiskit.circuit.library import ZZFeatureMap, TwoLocal
from qiskit_machine_learning.circuit.library import RawFeatureVector
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit_algorithms.optimizers import SPSA
import numpy as np
def run_vqc_experiment(
    feature_map_type: str,
    X_train,
    X_test,
    y_train,
    y_test,
    n_features: int,
    optimizer_iters: int = 100,
    reps: int = 3
):
    """
    Run the Variational Quantum Classifier experiment using the specified feature map.
    
    Args:
        feature_map_type (str): Either 'raw' (for RawFeatureVector) or 'zz' (for ZZFeatureMap).
        X_train, X_test: Training and testing data.
        y_train, y_test: Corresponding labels.
        n_features (int): Number of features (dimension) to use in the feature map.
        optimizer_iters (int): Number of iterations for the optimizer.
        reps (int): Number of repetitions for the ansatz.
        
    Returns:
        Tuple containing train and test accuracies.
    """


    # Convert inputs to numpy arrays if they're pandas Series/DataFrames    # Convert inputs to numpy arrays if they're pandas Series/DataFrames
    if hasattr(X_train, 'to_numpy'):
        print("Converting X_train from pandas to numpy")
        X_train_np = X_train.to_numpy()
    else:
        print("X_train is already numpy-compatible")
        X_train_np = np.array(X_train)
        
    if hasattr(X_test, 'to_numpy'):
        print("Converting X_test from pandas to numpy")
        X_test_np = X_test.to_numpy()
    else:
        print("X_test is already numpy-compatible")
        X_test_np = np.array(X_test)
        
    if hasattr(y_train, 'to_numpy'):
        print("Converting y_train from pandas to numpy")
        y_train_np = y_train.to_numpy()
    else:
        print("y_train is already numpy-compatible")
        y_train_np = np.array(y_train)
        
    if hasattr(y_test, 'to_numpy'):
        print("Converting y_test from pandas to numpy")
        y_test_np = y_test.to_numpy()
    else:
        print("y_test is already numpy-compatible")
        y_test_np = np.array(y_test)
    
    # Choose feature map based on the input parameter.
    if feature_map_type.lower() == "raw":
        feature_map = RawFeatureVector(feature_dimension=n_features)
    elif feature_map_type.lower() == "zz":
        feature_map = ZZFeatureMap(n_features)
    else:
        raise ValueError("Unknown feature map type. Choose 'raw' or 'zz'.")
    
    # Build the ansatz
    print(feature_map.num_qubits)
    ansatz = TwoLocal(feature_map.num_qubits, ['ry', 'rz'], 'cz', reps=reps)
    print("Ansatz built.")
    # Initialize and run the VQC
    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        loss="cross_entropy",
        optimizer=SPSA(maxiter=optimizer_iters)
    )
    print("VQC initialized.")
    vqc.fit(X_train_np, y_train_np)
    print("VQC trained.")
    train_accuracy = vqc.score(X_train_np, y_train_np)
    test_accuracy = vqc.score(X_test_np, y_test_np)
    return train_accuracy, test_accuracy
