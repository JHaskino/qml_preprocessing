import json
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import yaml
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit.circuit.library import ZZFeatureMap, TwoLocal, RealAmplitudes, EfficientSU2, PauliFeatureMap
from qiskit_algorithms.optimizers import SPSA, COBYLA
import pandas as pd
from multiprocessing import Process

import src.dataset_subclasses as ds
from autoencoder_subclasses import TitanicSurvivalOneHotAutoencoder, TitanicSurvivalEmbeddingAutoencoder, TitanicSurvivalDeepEmbeddingAutoencoder



# Set OpenMP threading for Qiskit's simulators
os.environ["OMP_NUM_THREADS"] = str(int(os.cpu_count() * 0.8))  # Use 80% of cores
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["NUMEXPR_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]



def run_experiment1(X_train, X_test, y_train, y_test, n_qubits: int, dataset_name: str):
    """Train and evaluate a VQC model on a given dataset split."""
    print(f"\n=== Running VQC on {dataset_name} ({n_qubits} qubits) ===")

    start_time = time.time()

    # Create components
    # feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2)
    ansatz = RealAmplitudes(num_qubits=n_qubits, reps=3, entanglement="full")
    optimizer = COBYLA(maxiter=1000)

    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=3)
    # ansatz = EfficientSU2(num_qubits=n_qubits, reps=2, entanglement="full")
    # optimizer = SPSA(maxiter=300, learning_rate=0.1, perturbation=0.05)


    # List to gather loss values
    loss_vals = []

    # Callback for training
    def callback(weights, loss_value):
        loss_vals.append(loss_value)
        if len(loss_vals) % 10 == 0:
            print(f"[{dataset_name}] Iteration {len(loss_vals)} - Loss: {loss_value:.4f}")

    # Define VQC
    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        loss="cross_entropy",
        callback=callback
    )

    # Train
    vqc.fit(X_train, y_train)

    # Save loss plot
    fig, ax = plt.subplots()
    ax.plot(range(len(loss_vals)), loss_vals, label="Loss")
    ax.set_title(f"Loss vs Iteration - {dataset_name}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True)
    plot_path = Path(f"results/plots/loss_plot_{dataset_name}_{time.strftime('%y%m%d%H%M')}.png")
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"Final loss plot saved to {plot_path.absolute()}")

    # Score the model
    train_acc = vqc.score(X_train, y_train)
    test_acc = vqc.score(X_test, y_test)
    y_pred = vqc.predict(X_test)

    # Time taken
    minutes, seconds = divmod(time.time() - start_time, 60)

    # Print report
    print(f"{dataset_name} complete in {minutes:.0f}m {seconds:.1f}s")
    print(f"Training accuracy: {train_acc:.4f}")
    print(f"Testing accuracy: {test_acc:.4f}")
    print(f"Classification report:\n{classification_report(y_test, y_pred, zero_division=0)}")


def main1():
    # Each tuple: (dataset_name, preprocessor class, num_qubits)
    dataset_configs = [
        ("TitanicSurvival", ds.TitanicSurvivalFAMDPreprocessor, 7),
        ("TitanicClass", ds.TitanicClassFAMDPreprocessor, 9),
        ("Obesity", ds.ObesityFAMDPreprocessor, 4),
        # ("Coverage", ds.CoverageFAMDPreprocessor, 8)
    ]

    for name, PreprocessorClass, n_qubits in dataset_configs:
        print(f"\n--- Preprocessing {name} dataset ---")
        preprocessor = PreprocessorClass()
        X_train, X_test, y_train_raw, y_test_raw = preprocessor.process_dataset()


        

        
        run_experiment(X_train, X_test, y_train, y_test, n_qubits, name)


def run_experiment(X_train, X_test, y_train, y_test, n_qubits: int, dataset_name: str):
    print(f"\n\033[92m=== Running VQC on {dataset_name} ({n_qubits} qubits) ===\033[0m")  # Green

    start_time = time.time()
    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=3)
    ansatz = RealAmplitudes(num_qubits=n_qubits, reps=3, entanglement="full")
    optimizer = COBYLA(maxiter=1000)

    loss_vals = []

    def callback(weights, loss_value):
        loss_vals.append(loss_value)
        if len(loss_vals) % 10 == 0:
            print(f"[{dataset_name}] Iteration {len(loss_vals)} - Loss: {loss_value:.4f}")

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        loss="cross_entropy",
        callback=callback
    )

    try:
        vqc.fit(X_train, y_train)
    except KeyboardInterrupt:
        print(f"\n\033[91m[{dataset_name}] Training interrupted early.\033[0m")  # Red

    finally:
        # Save loss plot regardless
        fig, ax = plt.subplots()
        ax.plot(range(len(loss_vals)), loss_vals, label="Loss")
        ax.set_title(f"Loss vs Iteration - {dataset_name}")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True)
        plot_path = Path(f"results/plots/loss_plot_{dataset_name}_{time.strftime('%y%m%d%H%M')}.png")
        fig.savefig(plot_path)
        plt.close(fig)
        print(f"\033[95m[{dataset_name}] Final loss plot saved to {plot_path.absolute()}\033[0m")  # Magenta

        # Score the model with available parameters
        try:
            train_acc = vqc.score(X_train, y_train)
            test_acc = vqc.score(X_test, y_test)
            y_pred = vqc.predict(X_test)

            print(f"\n\033[93m[{dataset_name}] Final evaluation:\033[0m")  # Yellow
            print(f"\033[93mTraining accuracy: {train_acc:.4f}\033[0m")  # Yellow
            print(f"\033[93mTesting accuracy: {test_acc:.4f}\033[0m")  # Yellow
            print(f"\033[93mClassification report:\n{classification_report(y_test, y_pred, zero_division=0)}\033[0m")  # Yellow

        except Exception as e:
            print(f"\033[91m[{dataset_name}] Evaluation failed due to: {e}\033[0m")  # Red

        minutes, seconds = divmod(time.time() - start_time, 60)
        print(f"[{dataset_name}] Time taken: {minutes:.0f}m {seconds:.1f}s")


def main():
    # dataset_configs = [
    #     ("TitanicSurvival", ds.TitanicSurvivalFAMDPreprocessor, 7),
    #     ("TitanicClass", ds.TitanicClassFAMDPreprocessor, 9),
    #     ("Obesity", ds.ObesityFAMDPreprocessor, 4),
    # ]
    # dataset_configs = [
    #     ("TitanicSurvival", ds.TitanicSurvivalScalerPreprocessor, 2),
    #     ("TitanicClass", ds.TitanicClassScalerPreprocessor, 2),
    #     ("Obesity", ds.ObesityScalerPreprocessor, 3),
    # ]

    dataset_configs = [
        ("TitanicOH", TitanicSurvivalOneHotAutoencoder, 2),
        ("TitanicEmb", TitanicSurvivalEmbeddingAutoencoder, 2),
        ("TitanicEmbDeep", TitanicSurvivalDeepEmbeddingAutoencoder, 3),
    ]


    processes = []

    for name, PreprocessorClass, n_qubits in dataset_configs:
        def worker(name=name, PreprocessorClass=PreprocessorClass):
            print(f"\033[94m[{name}] Worker started\033[0m")  # Blue

            print(f"\033[94m[{name}] Preprocessing dataset...\033[0m")  # Blue
            preprocessor = PreprocessorClass()
            X_train, X_test, y_train_raw, y_test_raw = preprocessor.process_dataset()
            n_qubits = X_train.shape[1]
            X_train = pd.DataFrame(X_train)
            X_test = pd.DataFrame(X_test)
            X_train = X_train.select_dtypes(exclude=['category'])
            X_test = X_test.select_dtypes(exclude=['category'])
            print(X_train.columns)
            print(X_train.dtypes)

            y_train = pd.Series(y_train_raw).reset_index(drop=True).to_numpy()
            y_test = pd.Series(y_test_raw).reset_index(drop=True).to_numpy()

            print(f"\033[94m[{name}] Starting experiment with {n_qubits} qubits...\033[0m")  # Blue
            run_experiment(X_train, X_test, y_train, y_test, n_qubits, name)
            print(f"\033[94m[{name}] Experiment complete. Worker exiting.\n\033[0m")  # Blue

        p = Process(target=worker)
        p.start()
        processes.append(p)

    print("\033[94mWaiting for all workers to complete...\033[0m")  # Blue
    for p in processes:
        p.join()

    print("\033[94mAll experiments complete.\033[0m")  # Blue


if __name__ == "__main__":
    main()


