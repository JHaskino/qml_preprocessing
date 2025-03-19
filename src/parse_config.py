from qiskit.circuit.library import ZZFeatureMap, TwoLocal, RealAmplitudes, EfficientSU2, PauliFeatureMap
from qiskit_algorithms.optimizers import SPSA, COBYLA
from qiskit_machine_learning.circuit.library import RawFeatureVector


# Mapping dictionaries to convert YAML string names into Qiskit objects with their parameter profiles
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
            "alpha": 0.5
        }
    }
}

ANSATZ_MAPS = {
    "TwoLocal": {
        "class": TwoLocal,
        "params": {
            "reps": 3,
            #"rotation_blocks": ["ry", "rz"],
            #"entanglement_blocks": "cx",
            "entanglement": "full",
        }
    },
    "RealAmplitudes": {
        "class": RealAmplitudes,
        "params": {
            "reps": 3,
            "entanglement": "full"
        }
    },
    "EfficientSU2": {
        "class": EfficientSU2,
        "params": {
            "reps": 3,
            "entanglement": "full",
            #"su2_gates": ["ry", "rz"]
        }
    }
}

OPTIMIZER_MAPS = {
    "SPSA": {
        "class": SPSA,
        "params": {
            "maxiter": 100,
            "learning_rate": 0.01,
            "perturbation": 0.1
        }
    },
    "COBYLA": {
        "class": COBYLA,
        "params": {
            "maxiter": 100,
            "tol": 0.0001,
            "rhobeg": 0.1
        }
    }
}

LOSS_MAPS = {
    "cross_entropy": "cross_entropy"
}

def extract_featuremap(fm_config, n_features):
    """Extract and instantiate a feature map from its configuration."""
    fm_name = fm_config["name"]
    if fm_name not in FEATURE_MAPS:
        raise ValueError(f"Unknown feature map name: {fm_name}")
    
    # Get the feature map profile
    fm_profile = FEATURE_MAPS[fm_name]
    fm_class = fm_profile["class"]
    
    # Start with default parameters from the profile
    params = fm_profile["params"].copy()
    
    # Override with user-provided parameters
    for key, value in fm_config.items():
        if key != "name" and key in params:
            params[key] = value
    
    # Set feature dimension from n_features if not explicitly provided
    params["feature_dimension"] = fm_config.get("dimension", n_features)
    
    # Filter out None values to use class defaults
    filtered_params = {k: v for k, v in params.items() if v is not None}
    
    # Instantiate the feature map with the parameters
    return fm_class(**filtered_params)

def extract_ansatz(ansatz_config, num_qubits):
    """Extract and instantiate an ansatz from its configuration."""
    ansatz_name = ansatz_config["name"]
    if ansatz_name not in ANSATZ_MAPS:
        raise ValueError(f"Unknown ansatz name: {ansatz_name}")
    
    # Get the ansatz profile
    ansatz_profile = ANSATZ_MAPS[ansatz_name]
    ansatz_class = ansatz_profile["class"]
    
    # Start with default parameters from the profile
    params = ansatz_profile["params"].copy()
    
    # Override with user-provided parameters
    for key, value in ansatz_config.items():
        if key != "name" and key in params:
            params[key] = value
    
    # Set num_qubits from feature map
    params["num_qubits"] = num_qubits
    
    # Filter out None values to use class defaults
    filtered_params = {k: v for k, v in params.items() if v is not None}
    
    # Instantiate the ansatz with the parameters
    return ansatz_class(**filtered_params)

def extract_optimizer(optimizer_config):
    """Extract and instantiate an optimizer from its configuration."""
    optimizer_name = optimizer_config["name"]
    if optimizer_name not in OPTIMIZER_MAPS:
        raise ValueError(f"Unknown optimizer name: {optimizer_name}")
    
    # Get the optimizer profile
    optimizer_profile = OPTIMIZER_MAPS[optimizer_name]
    optimizer_class = optimizer_profile["class"]
    
    # Start with default parameters from the profile
    params = optimizer_profile["params"].copy()
    
    # Override with user-provided parameters
    for key, value in optimizer_config.items():
        if key != "name" and key in params:
            params[key] = value
    
    # Filter out None values to use class defaults
    filtered_params = {k: v for k, v in params.items() if v is not None}
    
    # Instantiate the optimizer with the parameters
    return optimizer_class(**filtered_params)

def extract_loss(loss_config):
    """Extract the loss setting from its configuration."""
    loss_name = loss_config.get("name", "cross_entropy")
    return LOSS_MAPS.get(loss_name, loss_name)

def unpack_experiments(experiments_config, n_features):
    """
    Unpack a list of experiment configurations.
    
    Returns a list of dictionaries with proper Qiskit objects and original configs.
    """
    experiments = []
    for model in experiments_config:
        # Extract original configurations
        fm_config = model["feature_map"]
        ansatz_config = model["ansatz"]
        optimizer_config = model["optimizer"]
        loss_config = model["loss"]
        
        # Create objects
        fm = extract_featuremap(fm_config, n_features)
        ansatz = extract_ansatz(ansatz_config, fm.num_qubits)
        optimizer = extract_optimizer(optimizer_config)
        loss = extract_loss(loss_config)
        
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


def parse_config(config):

    sample_fraction = config["dataset"]["sample_fraction"]
    n_features = config["dataset"]["n_components"]
    n_iter = config["dataset"]["n_iterations"]
    
    experiments = unpack_experiments(config["experiments"], n_features)

    return experiments, sample_fraction, n_features, n_iter