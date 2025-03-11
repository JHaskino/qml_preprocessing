from qiskit.circuit.library import ZZFeatureMap, TwoLocal
from qiskit_machine_learning.circuit.library import RawFeatureVector
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit_algorithms.optimizers import SPSA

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
    vqc.fit(X_train, y_train)
    print("VQC trained.")
    train_accuracy = vqc.score(X_train, y_train)
    test_accuracy = vqc.score(X_test, y_test)
    return train_accuracy, test_accuracy
