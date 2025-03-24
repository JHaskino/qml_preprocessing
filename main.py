import json
import time
import numpy as np
import matplotlib.pyplot as plt
import yaml
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
from qiskit_machine_learning.algorithms.classifiers import VQC
import gc
from src.pipeline import PreprocessingPipeline
from src.parse_config import parse_config


import os

# Set OpenMP threading for Qiskit’s simulators (try 80% of available cores)
os.environ["OMP_NUM_THREADS"] = str(int(os.cpu_count() * 0.8))  # Example: Use 80% of cores
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["NUMEXPR_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]


def create_callback(experiment_idx: int, timestamp: str):
    """Creates a callback function for tracking VQC progress"""
    print("Creating callback", flush=True)
    values = []
    
    def callback(weights: np.ndarray, value: float) -> None:
        values.append(value)
        # Force flush the output to ensure it appears in remote environments
        print(f"Iteration: {len(values)}, Loss: {value:.3f}", flush=True)
        print(f"Values length: {len(values)}", flush=True)
        print(f"Current loss: {round(value, 3)}", flush=True)

    def save_plot():
        print(f"Saving plot with {len(values)} data points", flush=True)
        if len(values) == 0:
            print("WARNING: No values were collected during training!", flush=True)
            
        plt.figure(figsize=(10, 6))
        plt.plot(values, label='Loss value')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title(f'VQC Training Progress - Experiment {experiment_idx + 1}')
        plt.legend()
        
        # Create results directory structure
        results_dir = Path("results")
        plots_dir = results_dir / "plots"
        results_dir.mkdir(exist_ok=True, parents=True)
        plots_dir.mkdir(exist_ok=True, parents=True)
        
        # Save the plot
        plot_path = plots_dir / f'callback_plot_{experiment_idx + 1}_{timestamp}.png'
        plt.savefig(plot_path)
        plt.close()
    
    callback.save_plot = save_plot
    return callback


def run_experiments(experiments: list, X_train, X_test, y_train, y_test, timestamp: str):
    """Loop through the experiments, build a VQC for each configuration, train and evaluate the model, then return the results."""

    results = []

    # Experiment loop
    for idx, exp_config in enumerate(experiments):
        print(f"Experiment {idx + 1} of {len(experiments)}")
        
        # Pretty print the YAML config using yaml.dump
        print("Configuration:")
        print(yaml.dump(exp_config["yaml_config"], default_flow_style=False, sort_keys=False, indent=2))
        
        start_time = time.time()

        # Create callback
        callback = create_callback(idx, timestamp)

        # Define VQC
        vqc = VQC(
            feature_map=exp_config["feature_map"],
            ansatz=exp_config["ansatz"],
            optimizer=exp_config["optimizer"],
            loss=exp_config["loss"],
            callback=callback
        )

        print(f"Optimizer Parameters: {exp_config['optimizer'].__dict__}")
        print("Fitting VQC")

        # Fit VQC
        vqc.fit(X_train, y_train)

        # Save the progress plot
        callback.save_plot()

        # Score VQC
        print("Scoring VQC")
        train_acc = vqc.score(X_train, y_train)
        test_acc = vqc.score(X_test, y_test)

        # Predict labels
        y_pred = vqc.predict(X_test)

        # Print model performance
        print(accuracy_score(y_test, y_pred))
        print(classification_report(y_test, y_pred, zero_division=0))
        
        # Record and convert execution time
        execution_time = time.time() - start_time
        minutes, seconds = divmod(execution_time, 60)
        execution_time_str = f"{int(minutes)}m {int(seconds)}s"

        # Create a readable configuration dictionary
        config_details = {
            "feature_map": {
                "name": exp_config["feature_map"].__class__.__name__,
                "config": exp_config["yaml_config"]["feature_map"]
            },
            "ansatz": {
                "name": exp_config["ansatz"].__class__.__name__,
                "config": exp_config["yaml_config"]["ansatz"]
            },
            "optimizer": {
                "name": exp_config["optimizer"].__class__.__name__,
                "config": exp_config["yaml_config"]["optimizer"]
            },
            "loss": exp_config["loss"]
        }

        # Record experiment results
        experiment_result = {
            "experiment": idx + 1,
            "configuration": config_details,
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "execution_time": execution_time_str
        }
        results.append(experiment_result)

        del vqc, callback, y_pred
        gc.collect()
        print(f"Completed in {execution_time_str}")
    return results

def main():
    # Load configuration from YAML file
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Generate a timestamp for the results filename
    timestamp = time.strftime("%Y%m%d%H%M")
        
    # Unpack preprocessing parameters and experiment configurations
    experiments, sample_fraction, n_features, n_iter = parse_config(config)

    csv_path = Path("data/obesity_dataset.csv")
    print(csv_path)
    # Define the preprocessing pipeline
    pipeline = PreprocessingPipeline(sample_fraction=sample_fraction, n_features=n_features, n_iter=n_iter, csv_path=csv_path)

    # Run the pipeline
    X_train, X_test, y_train, y_test, famd = pipeline.run_pipeline()

    # Run each experiments
    results = run_experiments(experiments, X_train, X_test, y_train, y_test, timestamp)

    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True, parents=True)

    # Write experiment results to a JSON file
    results_filename = results_dir / f"experiment_results_{timestamp}.json"
    with open(results_filename, "w", encoding="utf-8") as result_file:
        json.dump(results, result_file, indent=4)

    # Print out accuracy for each experiment
    for result in results:
        print(f"Experiment {result['experiment']}: Train Accuracy = {result['train_accuracy']:.4f}, "f"Test Accuracy = {result['test_accuracy']:.4f}")


if __name__ == "__main__":
    main()
