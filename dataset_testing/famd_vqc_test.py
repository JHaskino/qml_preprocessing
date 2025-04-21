import os
import time
import json
from pathlib import Path
import multiprocessing
from multiprocessing import Process
import yaml

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.metrics import accuracy_score, classification_report
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit.circuit.library import ZZFeatureMap, TwoLocal, RealAmplitudes, EfficientSU2, PauliFeatureMap
from qiskit_algorithms.optimizers import SPSA, COBYLA, ADAM


from src.plots import save_loss_plot
import src.dataset_subclasses as ds
import src.aes.ae_subclasses as ae

# Set OpenMP threading for Qiskit's simulators
os.environ["OMP_NUM_THREADS"] = str(int(os.cpu_count() * 0.8))  # Use 80% of cores
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["NUMEXPR_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]



def run_experiment_config(X_train, X_test, y_train, y_test, n_qubits: int, dataset_name: str):
    """Train and evaluate a VQC model on a given dataset split."""
    print(f"\n=== Running VQC on {dataset_name} ({n_qubits} qubits) ===")

    start_time = time.time()

    # Create components
    # feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2)
    ansatz = RealAmplitudes(num_qubits=n_qubits, reps=3, entanglement="full")
    # optimizer = COBYLA(maxiter=1000)
    optimizer = ADAM(maxiter=400)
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

def run_experiment(X_train, X_test, y_train, y_test, n_qubits: int, dataset_name: str, position: int = 0, maxiter: int = 175 ):
    """
    Train & evaluate VQC, showing text-based progress updates instead of progress bars.
    """
    print(f"\n\033[92m=== Running VQC on {dataset_name} ({n_qubits} qubits) ===\033[0m")  # Green
    start_time = time.time()

    # components
    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=3)
    ansatz = RealAmplitudes(num_qubits=n_qubits, reps=3, entanglement="full")
    optimizer = COBYLA(maxiter=maxiter)


    loss_vals = []
    # create a tqdm bar
    bar_desc = f"{dataset_name}:{multiprocessing.current_process().name}"
    pbar = tqdm(
        total=maxiter,
        desc=bar_desc,
        position=position,
        leave=True,
        dynamic_ncols=True
    )

    def callback(weights, loss_value):
        loss_vals.append(loss_value)
        pbar.update(1)
        # Calculate current iteration and percentage
        current_iter = len(loss_vals)
        percentage = (current_iter / maxiter) * 100 if maxiter > 0 else 0
        pbar.set_postfix({
            'iter': f"{current_iter}/{maxiter}",
            'progress': f"{percentage:.1f}%",
            'loss': f"{loss_value:.4f}"
        })

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        loss="cross_entropy",
        callback=callback
    )

    try:
        vqc.fit(X_train, y_train)
        pbar.close()
    except KeyboardInterrupt:
        pbar.close()
        print(f"\n\033[91m\n[{dataset_name}] Training interrupted early.\033[0m")  # Red

    finally:
        # Save loss plot regardless
        plot_path = save_loss_plot(loss_vals, dataset_name)
        print(f"\033[95m\n[{dataset_name}] Final loss plot saved to {plot_path.absolute()}\033[0m")  # Magenta

        # Score the model with available parameters
        try:
            train_acc = vqc.score(X_train, y_train)
            test_acc = vqc.score(X_test, y_test)
            y_pred = vqc.predict(X_test)

            print(f"\n\033[93m[{dataset_name}] Final evaluation:\033[0m")  # Yellow
            print(f"\033[93m\nTraining accuracy: {train_acc:.4f}\033[0m")  # Yellow
            print(f"\033[93mTesting accuracy: {test_acc:.4f}\033[0m")  # Yellow
            print(f"\033[93m\nClassification report:\n{classification_report(y_test, y_pred, zero_division=0)}\033[0m")  # Yellow

        except Exception as e:
            print(f"\033[91m[{dataset_name}] Evaluation failed due to: {e}\033[0m")  # Red

        minutes, seconds = divmod(time.time() - start_time, 60)
        print(f"\n[{dataset_name}] Time taken: {minutes:.0f}m {seconds:.1f}s")



def run_experiment1(X_train, X_test, y_train, y_test, n_qubits: int, dataset_name: str):
    print(f"\n\033[92m=== Running VQC on {dataset_name} ({n_qubits} qubits) ===\033[0m")  # Green

    start_time = time.time()
    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=3)
    ansatz = RealAmplitudes(num_qubits=n_qubits, reps=3, entanglement="full")
    optimizer = COBYLA(maxiter=400)
    # optimizer = ADAM(maxiter=400)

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
        plot_path = save_loss_plot(loss_vals, dataset_name)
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


def run_preprocessing(name, preprocessorclass, ae_dim):
    # Limit threads during preprocessing/autoencoder phase
    n_threads = "4"
    os.environ["OMP_NUM_THREADS"] = n_threads
    os.environ["OPENBLAS_NUM_THREADS"] = n_threads
    os.environ["MKL_NUM_THREADS"] = n_threads
    os.environ["VECLIB_MAXIMUM_THREADS"] = n_threads
    os.environ["NUMEXPR_NUM_THREADS"] = n_threads
    
    print(f"\033[94m\n[{name}] Preprocessing with {n_threads} threads\033[0m")

    # Define and run the preprocessing
    preprocessor = preprocessorclass(ae_dim=ae_dim)
    
    # Pass the dataset name to the run_steps method
    return preprocessor.run_steps()

def preprocess_worker(name, preprocessorclass, ae_dim, return_dict):
    # Run the preprocessing
    result = run_preprocessing(name, preprocessorclass, ae_dim)
    # Store the result in the shared dictionary
    return_dict[name] = result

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

    # dataset_configs = [
    #     ("TitanicOH", ae.TitanicSurvivalOneHotAutoencoder, 2),
    #     ("TitanicEmb", ae.TitanicSurvivalEmbeddingAutoencoder, 2),
    #     ("TitanicEmbDeep", ae.TitanicSurvivalDeepEmbeddingAutoencoder, 3),
    dataset_configs = [
        ("TitanicSurvival_EmbeddedAE_Scaled", ae.TitanicSurvival_EmbeddedAE_Scaled, 1),
        ("TitanicSurvival_OneHotAE_Scaled", ae.TitanicSurvival_OneHotAE_Scaled, 2),
        ("TitanicClass_EmbeddedAE_Scaled", ae.TitanicClass_EmbeddedAE_Scaled, 1),
        # ("TitanicClass_OneHotAE_Scaled", ae.TitanicClass_OneHotAE_Scaled, 1),
        # ("Obesity_EmbeddedAE_Scaled", ae.Obesity_EmbeddedAE_Scaled, 1),
        # ("Obesity_OneHotAE_Scaled", ae.Obesity_OneHotAE_Scaled, 1),
        # ("Coverage_EmbeddedAE_Scaled", ae.Coverage_EmbeddedAE_Scaled, 1),
        # ("Coverage_OneHotAE_Scaled", ae.Coverage_OneHotAE_Scaled, 1)
        # ("Coverage_CatAE_NumPCA_Scaled", ae.Coverage_CatAE_NumPCA_Scaled, 1),
        # ("Obesity_CatAE_NumPCA_Scaled", ae.Obesity_CatAE_NumPCA_Scaled, 1),

    ]
    # TODO: Create autoencoder pipeline for multiple instances of autoencoders
    # reprocess all datasets in batches
    batch_size = 2  # Number of concurrent preprocessing jobs
    preprocessed_data = {}
    
    for i in range(0, len(dataset_configs), batch_size):
        # Get the current batch of dataset configs
        batch = dataset_configs[i:i + batch_size]
        
        # Create a manager for multiprocessing
        with multiprocessing.Manager() as manager:
            # Create a shared dictionary to store the results
            return_dict = manager.dict()
            processes = []
            
            print(f"\033[94mPreprocessing batch {i//batch_size + 1}\033[0m")

            # Create a process for each dataset in the batch
            for idx, (name, preprocessorclass, ae_dim) in enumerate(batch):
                process = Process(
                    target=preprocess_worker,
                    args=(name, preprocessorclass, ae_dim, return_dict)
                )
                processes.append(process)
                process.start()
                time.sleep(2)  # Stagger start times
            
            # Wait for all processes to complete
            for process in processes:
                process.join()

            # Update the preprocessed data dictionary with the results from this batch
            preprocessed_data.update(dict(return_dict))
            
        print(f"\033[94mPreprocessing batch {i//batch_size + 1} complete\033[0m")

    # Reset thread count for VQCs
    n_threads = str(int(os.cpu_count() * 0.8))
    os.environ["OMP_NUM_THREADS"] = n_threads
    os.environ["OPENBLAS_NUM_THREADS"] = n_threads
    os.environ["MKL_NUM_THREADS"] = n_threads
    os.environ["VECLIB_MAXIMUM_THREADS"] = n_threads
    os.environ["NUMEXPR_NUM_THREADS"] = n_threads

    # Run all VQC processes together
    processes = []
    for idx, (name, preprocessorclass, ae_dim) in enumerate(dataset_configs):
        # Get the preprocessed data splits
        X_train, X_test, y_train_raw, y_test_raw = preprocessed_data[name]
        
        
        # Create a process for each VQC experiment
        process = Process(target=vqc_worker, args=(name, X_train, X_test, y_train_raw, y_test_raw, idx))
        process.start()
        processes.append(process)

    print("\033[94mWaiting for all VQC processes to complete...\033[0m")
    for process in processes:
        process.join()

    print("\033[94mAll experiments complete.\033[0m")

def vqc_worker(name, X_train, X_test, y_train_raw, y_test_raw, position):
    # Get the number of qubits
    n_qubits = X_train.shape[1]
    # Convert the data splits to dataframes and numpy arrays
    X_train_df = pd.DataFrame(X_train)
    X_test_df = pd.DataFrame(X_test)
    y_train = pd.Series(y_train_raw).reset_index(drop=True).to_numpy()
    y_test = pd.Series(y_test_raw).reset_index(drop=True).to_numpy()
    
    # Run the VQC experiment
    print(f"\033[94m\n[{name}] Starting VQC experiment with {n_qubits} qubits...\033[0m")
    run_experiment(X_train_df, X_test_df, y_train, y_test, n_qubits, name, position=position)
        
if __name__ == "__main__":
    main()


