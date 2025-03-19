from src.pipeline import PreprocessingPipeline
from sklearn.metrics import accuracy_score, classification_report
import json
import yaml
from qiskit_machine_learning.algorithms.classifiers import VQC
from src.parse_config import unpack_experiments
import numpy as np
import matplotlib.pyplot as plt
from typing import Callable
from pathlib import Path
import time

from qiskit.circuit.library import ZZFeatureMap, TwoLocal, RealAmplitudes, EfficientSU2
from qiskit_algorithms.optimizers import SPSA, COBYLA
from qiskit_machine_learning.circuit.library import RawFeatureVector



def create_callback(experiment_idx: int, timestamp: str) -> Callable[[np.ndarray, float], None]:
    """
    Creates a callback function for tracking VQC optimization progress.
    
    Args:
        experiment_idx: Index of the current experiment
        timestamp: Timestamp string for file naming
    """
    values = []
    
    def callback(weights: np.ndarray, value: float) -> None:
        values.append(value)
        print(f"Iteration: {len(values)}, Loss: {value}")  # Debugging
    def save_plot():
        plt.figure(figsize=(10, 6))
        plt.plot(values, label='Loss value')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title(f'VQC Training Progress - Experiment {experiment_idx + 1}')
        plt.legend()
        
        # Create results directory if it doesn't exist
        Path("results").mkdir(exist_ok=True)
        
        # Save the plot
        plt.savefig(f'results/plots/callback_plot_{experiment_idx + 1}_{timestamp}.png')
        plt.close()
    
    callback.save_plot = save_plot
    return callback

def run_experiments(experiments, X_train, X_test, y_train, y_test, timestamp):
    """
    Loop through the experiments, build a VQC for each configuration,
    train and evaluate the model, and then return the results.
    """
    # Ensure data is in the right format
    print(X_train.head())
    X_train = X_train.astype(np.float64) if hasattr(X_train, "astype") else np.array(X_train, dtype=np.float64)
    X_test = X_test.astype(np.float64) if hasattr(X_test, "astype") else np.array(X_test, dtype=np.float64)
    
    # Convert labels to numpy arrays if needed
    y_train = y_train.to_numpy() if hasattr(y_train, "to_numpy") else np.array(y_train)
    y_test = y_test.to_numpy() if hasattr(y_test, "to_numpy") else np.array(y_test)
    print(experiments)
    results = []
    for idx, exp_config in enumerate(experiments):
        print(f"Experiment {idx + 1} of {len(experiments)}")

        start_time = time.time()
        # Create callback for this experiment
        callback = create_callback(idx, timestamp)
        # optimizer = COBYLA(maxiter=300) 
        # feature_map = ZZFeatureMap(feature_dimension=X_train.shape[1])
        # ansatz = RealAmplitudes(num_qubits=X_train.shape[1], reps=6)
        vqc = VQC(
            feature_map=exp_config["feature_map"],
            ansatz=exp_config["ansatz"],
            optimizer=exp_config["optimizer"],
            loss=exp_config["loss"],
            callback=callback
        )
        print("Fitting VQC")
        vqc.fit(X_train, y_train)
        # Save the training progress plot
        callback.save_plot()
        
        print("Scoring VQC")
        train_acc = vqc.score(X_train, y_train)
        test_acc = vqc.score(X_test, y_test)

        y_pred = vqc.predict(X_test)
        
        print(accuracy_score(y_test, y_pred))
        print(classification_report(y_test, y_pred, zero_division=0))
        execution_time = time.time() - start_time

        # Convert execution time to minutes and seconds
        minutes, seconds = divmod(execution_time, 60)
        execution_time_str = f"{int(minutes)}m {int(seconds)}s"

        # Create a readable configuration dictionary
        config_details = {
            "feature_map": exp_config["feature_map"].__class__.__name__,
            "ansatz": exp_config["ansatz"].__class__.__name__,
            "optimizer": exp_config["optimizer"].__class__.__name__,
            "loss": exp_config["loss"]
        }


        experiment_result = {
            "experiment": idx + 1,
            "configuration": config_details,
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "execution_time": execution_time_str
        }
        results.append(experiment_result)
        print(f"Completed in {execution_time_str}")
    return results

def main():
    # Load configuration from YAML file
    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)
    
    dataset_config = config["dataset"]
    pipeline = PreprocessingPipeline(sample_fraction=dataset_config.get("sample_fraction", 0.1))

    X_train, X_test, y_train, y_test = pipeline.run_pipeline()

    # Unpack experiment configurations into a list of VQC configurations
    experiments = unpack_experiments(config["experiments"], n_features=X_train.shape[1])

    # Generate a timestamp for the results filename
    timestamp = time.strftime("%Y%m%d%H%M")

    # Run each experiment sequentially
    results = run_experiments(experiments, X_train, X_test, y_train, y_test, timestamp)

    # Write results to a JSON file with a timestamp in the filename
    results_filename = f"results/experiment_results_{timestamp}.json"
    with open(results_filename, "w") as result_file:
        json.dump(results, result_file, indent=4)

    # Print out the results for each experiment
    for res in results:
        print(f"Experiment {res['experiment']}: Train Accuracy = {res['train_accuracy']:.4f}, "f"Test Accuracy = {res['test_accuracy']:.4f}")


if __name__ == "__main__":
    main()
