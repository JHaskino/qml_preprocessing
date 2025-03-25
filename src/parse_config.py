from qiskit.circuit.library import ZZFeatureMap, TwoLocal, RealAmplitudes, EfficientSU2, PauliFeatureMap
from qiskit_algorithms.optimizers import SPSA, COBYLA
from qiskit_machine_learning.circuit.library import RawFeatureVector
from pathlib import Path


"""Mapping dictionaries to convert YAML string names into qiskit objects with their parameter profiles"""

# Feature map profiles
FEATURE_MAPS = {
    "RawFeatureVector": {
        "class": RawFeatureVector,
        "params": {}
    },
    "ZZFeatureMap": {
        "class": ZZFeatureMap,
        "params": {
            "reps": 2,
            "entanglement": "full"
        }
    },
    "PauliFeatureMap": {
        "class": PauliFeatureMap,
        "params": {
            "reps": 2,
            "entanglement": "full",
            "alpha": 2,
            "paulis": None
        }
    }
}

# Ansatz profiles
ANSATZ_MAPS = {
    "TwoLocal": {
        "class": TwoLocal,
        "params": {
            "reps": 3,
            #"rotation_blocks": ["ry", "rz"],
            "entanglement_blocks": None,
            "entanglement": "full",
        }
    },
    "RealAmplitudes": {
        "class": RealAmplitudes,
        "params": {
            "reps": 3,
            "entanglement": "reverse_linear"
        }
    },
    "EfficientSU2": {
        "class": EfficientSU2,
        "params": {
            "reps": 3,
            "entanglement": "full",
            "su2_gates": None
        }
    }
}

# Optimizer profiles
OPTIMIZER_MAPS = {
    "SPSA": {
        "class": SPSA,
        "params": {
            "maxiter": 100,
            "learning_rate": None,
            "perturbation": None,
            "blocking": True,
            "resamplings": 1
        }
    },
    "COBYLA": {
        "class": COBYLA,
        "params": {
            "maxiter": 1000,
            "tol": None,
            "rhobeg": 1.0
        }
    }
}

# Loss profile (remove?)
LOSS_MAPS = {
    "cross_entropy": "cross_entropy"
}

def extract_featuremap(fm_config: dict, n_features: int):
    """Extract and create a feature map from its configuration"""

    # Extract feature map name and check if it exists
    fm_name = fm_config["name"]
    if fm_name not in FEATURE_MAPS:
        raise ValueError(f"Unknown feature map name: {fm_name}")
    
    # Get the feature map profile
    fm_profile = FEATURE_MAPS[fm_name]
    fm_class = fm_profile["class"]
    
    # Copy default parameters from the profile
    params = fm_profile["params"].copy()
    
    # Override with config parameters
    for key, value in fm_config.items():
        if key != "name" and key in params:
            params[key] = value
    
    # Filter out none values to use class defaults
    filtered_params = {key: value for key, value in params.items() if value is not None}
    
    # Add number of features to the parameters
    filtered_params["feature_dimension"] = n_features

    # Return the feature map object with the parameters
    return fm_class(**filtered_params)


def extract_ansatz(ansatz_config: dict, num_qubits: int):
    """Extract and create an ansatz from its configuration"""

    # Extract ansatz name and check if it exists
    ansatz_name = ansatz_config["name"]
    if ansatz_name not in ANSATZ_MAPS:
        raise ValueError(f"Unknown ansatz name: {ansatz_name}")
    
    # Get the ansatz profile
    ansatz_profile = ANSATZ_MAPS[ansatz_name]
    ansatz_class = ansatz_profile["class"]
    
    # Copy default parameters from the profile
    params = ansatz_profile["params"].copy()

    # Override with config parameters
    for key, value in ansatz_config.items():
        if key != "name" and key in params:
            params[key] = value
    
    # Set num_qubits from feature map
    params["num_qubits"] = num_qubits
    
    # Filter out none values to use class defaults
    filtered_params = {key: value for key, value in params.items() if value is not None}
    
    # Return the ansatz object with the parameters
    return ansatz_class(**filtered_params)


def extract_optimizer(optimizer_config: dict):
    """Extract and create an optimizer from its configuration."""

    # Extract optimizer name and check if it exists
    optimizer_name = optimizer_config["name"]
    if optimizer_name not in OPTIMIZER_MAPS:
        raise ValueError(f"Unknown optimizer name: {optimizer_name}")
    
    # Get the optimizer profile
    optimizer_profile = OPTIMIZER_MAPS[optimizer_name]
    optimizer_class = optimizer_profile["class"]
    
    # Copy default parameters from the profile
    params = optimizer_profile["params"].copy()

    # Override with config parameters
    for key, value in optimizer_config.items():
        if key != "name" and key in params:
            params[key] = value
    
    # Filter out none values to use class defaults
    filtered_params = {key: value for key, value in params.items() if value is not None}

    # Return the optimizer object with the parameters
    return optimizer_class(**filtered_params)

def extract_loss(loss_config: dict):
    """Extract the loss setting from its configuration, this is kinda useless"""

    # Extract loss name and check if it exists
    loss_name = loss_config.get("name", "cross_entropy")
    if loss_name not in LOSS_MAPS:
        raise ValueError(f"Unknown loss name: {loss_name}")
    
    # Return the loss setting
    return LOSS_MAPS.get(loss_name, loss_name)

def unpack_experiments(experiments_config: list, n_features: int) -> list:
    """Unpack a list of experiment configurations and returns a list of dictionaries with Qiskit objects and original configs for output"""

    experiments = []
    for model in experiments_config:
        # Extract original configurations
        fm_config = model["feature_map"]
        ansatz_config = model["ansatz"]
        optimizer_config = model["optimizer"]
        loss_config = model["loss"]
        
        # Create qiskit objects
        fm = extract_featuremap(fm_config, n_features)
        ansatz = extract_ansatz(ansatz_config, fm.num_qubits)
        optimizer = extract_optimizer(optimizer_config)
        loss = extract_loss(loss_config)
        
        # Add each experiment to the list
        experiments.append({
            "feature_map": fm,
            "ansatz": ansatz,
            "optimizer": optimizer,
            "loss": loss,
            "yaml_config": {
                "feature_map": fm_config,
                "ansatz": ansatz_config,
                "optimizer": optimizer_config,
                "loss": loss_config
            }
        })
    return experiments


def parse_config(config: dict):
    """Parse the config file and return the experiments, sample fraction, number of features, and number of iterations"""

    # Extract dataset parameters
    sample_fraction = config["dataset"]["sample_fraction"]
    n_features = config["dataset"]["n_components"]
    csv_path = Path(config["dataset"]["csv_path"])

    # Extract experiment configurations
    experiments = unpack_experiments(config["experiments"], n_features)

    return experiments, sample_fraction, n_features, csv_path