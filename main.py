import os
import time
import json
from pathlib import Path
import multiprocessing
from multiprocessing import Process
import pickle
from datetime import datetime
import yaml

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, ParameterGrid

from src.vqc_wrapper import VQCWrapper
from src.plots import save_loss_plot
import src.dataset_subclasses as ds
import src.aes.ae_subclasses as ae

# Set OpenMP threading for Qiskit's simulators
os.environ["OMP_NUM_THREADS"] = str(int(os.cpu_count() * 0.8))  # Use 80% of cores
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["NUMEXPR_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]



def run_experiment(X_train, X_test, y_train, y_test, n_qubits: int, dataset_name: str, position: int = 0, maxiter: int = 175 ):
    print(f"\n\033[92m=== Running VQC on {dataset_name} ({n_qubits} qubits) ===\033[0m")  # Green
    start_time = time.time()
    bar_desc = f"{dataset_name}:{multiprocessing.current_process().name}"
    

    vqc = VQCWrapper(
        n_qubits=n_qubits,
        bar_desc=bar_desc,
        position=position,
        loss="cross_entropy"
    )

    try:
        vqc.fit(X_train, y_train)
    except KeyboardInterrupt:
        vqc.pbar.close()
        print(f"\n\033[91m\n[{dataset_name}] Training interrupted early.\033[0m")  # Red

    finally:
        # Save loss plot regardless
        plot_path = save_loss_plot(vqc.loss_vals, dataset_name)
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


def run_gridsearch(X_train, X_test, y_train, y_test, n_qubits: int, dataset_name: str, position: int = 0, maxiter: int = 175):


    print(f"\n\033[92m=== Running VQC on {dataset_name} ({n_qubits} qubits) ===\033[0m")  # Green
    
    # Parameter grid
    param_grid = {
    # Feature map
    "feature_map": ["ZZ", "Pauli"],
    "feature_reps": [1, 2, 3],
    "feature_entanglement": ["full", "linear"],
    "alpha": [0.1, 0.01],
    # Ansatze
    "ansatz": ["RealAmplitudes", "TwoLocal"],
    "ansatz_reps": [1, 2, 3],
    "ansatz_entanglement": ["full", "linear"],
    # Optimiser
    "optimizer": ["COBYLA"],
    "maxiter": [150],
    # Learning Rate (SPSA)
    "learning_rate": [0.1, 0.01],
    }

    # Start timer
    start_time = time.time()

    # Flatten parameter grid into a list
    combos = list(ParameterGrid(param_grid))
    total  = len(combos)

    # Initialise best score and parameters
    best_score  = -np.inf
    best_params = None
    best_model = None

    # Outer progress bar tracks combo index
    outer_bar = tqdm(
        combos,
        desc=f"{dataset_name} grid [0/{total}]",
        position=position,
        leave=True,
        dynamic_ncols=True
    )

    try:
        for idx, params in enumerate(outer_bar, start=1):
            outer_bar.set_description(f"{dataset_name} grid [{idx}/{total}]")

            vqc = VQCWrapper(
                n_qubits=n_qubits,
                bar_desc=f"{dataset_name} Parameter Set: {idx}/{total}",
                position=position + 1,
                loss="cross_entropy",
                **params
            )

            vqc.loss_vals = []
            vqc.pbar = None

            try:
                vqc.fit(X_train, y_train)
            except KeyboardInterrupt:
                tqdm._instances.clear()
                print(f"\n\033[91m\n[{dataset_name}] Training interrupted early.\033[0m")
                raise

            score = vqc.score(X_test, y_test)

            if score > best_score:
                best_score = score
                best_params = params
                best_model = vqc

            vqc.pbar.close()

    except KeyboardInterrupt:
        print(f"\n\033[91m\n[{dataset_name}] Grid search interrupted early.\033[0m")

    finally:
        outer_bar.close()

        if best_model:
            # Save the best model to a timestamped file
            # model_dir = Path("results/models")
            # model_dir.mkdir(parents=True, exist_ok=True)  # Ensure directories exist

            # model_path = model_dir / f"{dataset_name}_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl"
            # with open(model_path, "wb") as f:
            #     pickle.dump(best_model, f)

            # print(f"\033[96m[{dataset_name}] Best model saved to {model_path.absolute()}\033[0m")  # Cyan


            # Save loss plot
            plot_path = save_loss_plot(best_model.loss_vals, dataset_name)
            print(f"\033[95m\n[{dataset_name}] Final loss plot saved to {plot_path.absolute()}\033[0m")

            try:
                train_acc = best_model.score(X_train, y_train)
                test_acc = best_model.score(X_test, y_test)
                y_pred = best_model.predict(X_test)

                print(f"\n\033[93m[{dataset_name}] Final evaluation:\033[0m")
                print(f"\033[93mBest params: {best_params}\033[0m")
                print(f"\033[93mBest score: {best_score:.4f}\033[0m")
                print(f"\033[93mTraining accuracy: {train_acc:.4f}\033[0m")
                print(f"\033[93mTesting accuracy: {test_acc:.4f}\033[0m")
                print(f"\033[93m\nClassification report:\n{classification_report(y_test, y_pred, zero_division=0)}\033[0m")

            except Exception as e:
                print(f"\033[91m[{dataset_name}] Evaluation failed due to: {e}\033[0m")

        minutes, seconds = divmod(time.time() - start_time, 60)
        print(f"\n[{dataset_name}] Time taken: {minutes:.0f}m {seconds:.1f}s")




def run_gridsearch_1(X_train, X_test, y_train, y_test, n_qubits: int, dataset_name: str, position: int = 0, maxiter: int = 175):

    print(f"\n\033[92m=== Running VQC on {dataset_name} ({n_qubits} qubits) ===\033[0m")  # Green
    start_time = time.time()

    # Set progress bar description for this dataset
    bar_desc = f"{dataset_name}:{multiprocessing.current_process().name}"
    
    # Initialize VQCWrapper with the current dataset parameters
    vqc = VQCWrapper(
        n_qubits=n_qubits,
        bar_desc=bar_desc,
        position=position,
        loss="cross_entropy"
    )

    param_grid = {
    # Feature map
    "feature_map":      ["ZZ", "Pauli"],
    "feature_reps":     [1, 2, 3],
    "entanglement":     ["full", "linear"],
    "alpha":            [0.1, 0.01],
    # Ansatze
    "ansatz":           ["RealAmplitudes", "TwoLocal"],
    "ansatz_reps":      [1, 2, 3],
    "entanglement":     ["full", "linear"],
    # Optimiser
    "optimizer":        ["COBYLA"],
    "maxiter":          [150],
    # Learning Rate (SPSA)
    "learning_rate":    [0.1, 0.01],
    }

    grid = GridSearchCV(
            estimator=vqc,
            param_grid=param_grid,
            cv=2,
            scoring="accuracy",
            verbose=2
        )
    # flatten into a list
    combos = list(ParameterGrid(param_grid))
    total  = len(combos)

    best_score  = -np.inf
    best_params = None

    # outer pbar tracks combo index
    outer = tqdm(
        combos,
        desc=f"{dataset_name} grid [0/{total}]",
        position=position,
        leave=True,
        dynamic_ncols=True
    )

    for idx, params in enumerate(outer, start=1):
        # update description to show index
        outer.set_description(f"{dataset_name} grid [{idx}/{total}]")

        # prepare a fresh wrapper for this combo
        vqc = VQCWrapper(
            n_qubits=n_qubits,
            bar_desc=f"{dataset_name} combo {idx}/{total}",
            position=position+1,   # nest its bar underneath
            loss="cross_entropy",
            **params
        )

        # clear any previous losses/bars
        vqc.loss_vals = []
        vqc.pbar      = None

        # try:
        #     vqc.fit(X_train, y_train)
        # except KeyboardInterrupt:
            # try:
            #     close_all_bars()
            # except AttributeError:
                # pass

        # evaluate on hold‑out (or do CV inside here if you like)
        score = vqc.score(X_test, y_test)

        if score > best_score:
            best_score  = score
            best_params = params

        # close the inner training bar so it doesn't clutter
        vqc.pbar.close()

    outer.close()
    print(f"\n[{dataset_name}] Best score {best_score:.4f} with params {best_params}")
    try:
        grid.fit(X_train, y_train)
        best = grid.best_estimator_
    except KeyboardInterrupt:
        # try:
        #     close_all_bars()
        # except AttributeError:
            # pass
        print(f"\n\033[91m\n[{dataset_name}] Training interrupted early.\033[0m")  # Red
        
    finally:
        # Save loss plot regardless
        plot_path = save_loss_plot(vqc.loss_vals, dataset_name)
        print(f"\033[95m\n[{dataset_name}] Final loss plot saved to {plot_path.absolute()}\033[0m")  # Magenta

        # Score the model with available parameters
        try:
            train_acc = best.score(X_train, y_train)
            test_acc = best.score(X_test, y_test)
            y_pred = best.predict(X_test)

            print(f"\n\033[93m[{dataset_name}] Final evaluation:\033[0m")  # Yellow
            print(f"\n\033[93mBest params: {grid.best_params_}\033[0m")
            print(f"\n\033[93mBest score: {grid.best_score_:.4f}\033[0m")
            print(f"\033[93m\nTraining accuracy: {train_acc:.4f}\033[0m")  # Yellow
            print(f"\033[93mTesting accuracy: {test_acc:.4f}\033[0m")  # Yellow
            print(f"\033[93m\nClassification report:\n{classification_report(y_test, y_pred, zero_division=0)}\033[0m")  # Yellow

        except Exception as e:
            print(f"\033[91m[{dataset_name}] Evaluation failed due to: {e}\033[0m")  # Red

        minutes, seconds = divmod(time.time() - start_time, 60)
        print(f"\n[{dataset_name}] Time taken: {minutes:.0f}m {seconds:.1f}s")
# def load_and_test_model(model_path, X_test, y_test):
#     """
#     Load a saved model from a pickle file and test it on new data.
    
#     Args:
#         model_path (str or Path): Path to the saved model pickle file
#         X_test (DataFrame or ndarray): Test features
#         y_test (ndarray): Test labels
        
#     Returns:
#         VQCWrapper: The reconstructed model
#     """
#     # Load the saved model data
#     with open(model_path, "rb") as f:
#         model_data = pickle.load(f)
    
#     # Extract the hyperparameters and model components
#     hyperparams = model_data['hyperparameters']
#     n_qubits = model_data['n_qubits']
    
#     # Create a new VQCWrapper instance with the saved hyperparameters
#     vqc = VQCWrapper(
#         n_qubits=n_qubits,
#         bar_desc="Loaded model",
#         **hyperparams
#     )
    
#     # Restore the model's state
#     if 'weights' in model_data and model_data['weights'] is not None:
#         vqc.weights = model_data['weights']
#     if 'best_parameters' in model_data and model_data['best_parameters'] is not None:
#         vqc.best_parameters = model_data['best_parameters']
#     if 'loss_vals' in model_data and model_data['loss_vals'] is not None:
#         vqc.loss_vals = model_data['loss_vals']
#     if 'feature_map_params' in model_data and model_data['feature_map_params'] is not None:
#         vqc.feature_map_params = model_data['feature_map_params']
#     if 'ansatz_params' in model_data and model_data['ansatz_params'] is not None:
#         vqc.ansatz_params = model_data['ansatz_params']
    
#     # Rebuild the quantum circuit components if needed
#     vqc._build_circuit()
    
#     # Test the model
#     test_acc = vqc.score(X_test, y_test)
#     y_pred = vqc.predict(X_test)
    
#     print(f"\nLoaded model test accuracy: {test_acc:.4f}")
#     print(f"\nClassification report:\n{classification_report(y_test, y_pred, zero_division=0)}")
    
#     return vqc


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
        # ("TitanicSurvival_OneHotAE_Scaled", ae.TitanicSurvival_OneHotAE_Scaled, 2),
        ("TitanicClass_EmbeddedAE_Scaled", ae.TitanicClass_EmbeddedAE_Scaled, 1),
        # ("TitanicClass_OneHotAE_Scaled", ae.TitanicClass_OneHotAE_Scaled, 1),
        ("Obesity_EmbeddedAE_Scaled", ae.Obesity_EmbeddedAE_Scaled, 1),
        # ("Obesity_OneHotAE_Scaled", ae.Obesity_OneHotAE_Scaled, 1),
        ("Coverage_EmbeddedAE_Scaled", ae.Coverage_EmbeddedAE_Scaled, 1),
        # ("Coverage_OneHotAE_Scaled", ae.Coverage_OneHotAE_Scaled, 1)
        ("Coverage_CatAE_NumPCA_Scaled", ae.Coverage_CatAE_NumPCA_Scaled, 1),
        ("Obesity_CatAE_NumPCA_Scaled", ae.Obesity_CatAE_NumPCA_Scaled, 1),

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
    run_gridsearch(X_train_df, X_test_df, y_train, y_test, n_qubits, name, position=position)
        
if __name__ == "__main__":
    main()


