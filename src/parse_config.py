from qiskit.circuit.library import ZZFeatureMap, TwoLocal, RealAmplitudes, EfficientSU2
from qiskit_algorithms.optimizers import SPSA, COBYLA
from qiskit_machine_learning.circuit.library import RawFeatureVector


# Mapping dictionaries to convert YAML string names into Qiskit objects
FEATURE_MAPS = {
    "RawFeatureVector": RawFeatureVector,
    "ZZFeatureMap": ZZFeatureMap
}

ANSATZ_MAPS = {
    "TwoLocal": TwoLocal,
    "RealAmplitudes": RealAmplitudes,
    "EfficientSU2": EfficientSU2
}

OPTIMIZER_MAPS = {
    "SPSA": SPSA,
    "COBYLA": COBYLA
}

LOSS_MAPS = {
    "cross_entropy": "cross_entropy"
    # If more loss types are needed, add them here.
}

def extract_featuremap(fm_config, n_features):
    """Extract and instantiate a feature map from its configuration."""
    # Use provided dimension if available; otherwise, fall back to FAMD n_features
    dimension = fm_config.get("dimension") or n_features
    fm_class = FEATURE_MAPS.get(fm_config["name"])
    if fm_class is None:
        raise ValueError(f"Unknown feature map name: {fm_config['name']}")
    # Instantiate the feature map with the chosen dimension
    return fm_class(dimension)

def extract_ansatz(ansatz_config, num_qubits):
    """Extract and instantiate an ansatz from its configuration."""
    ansatz_class = ANSATZ_MAPS.get(ansatz_config["name"])
    if ansatz_class is None:
        raise ValueError(f"Unknown ansatz name: {ansatz_config['name']}")
    reps = ansatz_config.get("reps", 3)
    # 'depth' can be used if the ansatz supports it; here, we use reps for TwoLocal
    return ansatz_class(num_qubits=num_qubits, reps=reps)

def extract_optimizer(optimizer_config):
    """Extract and instantiate an optimizer from its configuration."""
    optimizer_class = OPTIMIZER_MAPS.get(optimizer_config["name"])
    if optimizer_class is None:
        raise ValueError(f"Unknown optimizer name: {optimizer_config['name']}")
    maxiter = optimizer_config.get("maxiter", 100)
    learning_rate = optimizer_config.get("learning_rate")
    # For now, use maxiter; extend as needed for optimizers that use learning_rate.
    if optimizer_config["name"] == "SPSA":
        return optimizer_class(maxiter=maxiter)
    elif optimizer_config["name"] == "COBYLA":
        print(maxiter)
        return optimizer_class(maxiter=maxiter)
    else:
        return optimizer_class(maxiter=maxiter, learning_rate=learning_rate)

def extract_loss(loss_config):
    """Extract the loss setting from its configuration."""
    loss_name = loss_config.get("name", "cross_entropy")
    return LOSS_MAPS.get(loss_name, loss_name)

def unpack_experiments(experiments_config, n_features):
    """
    Unpack a list of experiment configurations.
    
    Returns a list of dictionaries with proper Qiskit objects.
    """

    print(experiments_config)
    experiments = []
    for model in experiments_config:
        fm = extract_featuremap(model["feature_map"], n_features)
        # The number of qubits is determined by the feature map instance
        ansatz = extract_ansatz(model["ansatz"], fm.num_qubits)
        optimizer = extract_optimizer(model["optimizer"])
        loss = extract_loss(model["loss"])
        experiments.append({
            "feature_map": fm,
            "ansatz": ansatz,
            "optimizer": optimizer,
            "loss": loss
        })
    return experiments