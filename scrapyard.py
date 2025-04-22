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


# def run_gridsearch_1(X_train, X_test, y_train, y_test, n_qubits: int, dataset_name: str, position: int = 0, maxiter: int = 175):

#     print(f"\n\033[92m=== Running VQC on {dataset_name} ({n_qubits} qubits) ===\033[0m")  # Green
#     start_time = time.time()

#     # Set progress bar description for this dataset
#     bar_desc = f"{dataset_name}:{multiprocessing.current_process().name}"
    
#     # Initialize VQCWrapper with the current dataset parameters
#     vqc = VQCWrapper(
#         n_qubits=n_qubits,
#         bar_desc=bar_desc,
#         position=position,
#         loss="cross_entropy"
#     )

#     param_grid = {
#     # Feature map
#     "feature_map":      ["ZZ", "Pauli"],
#     "feature_reps":     [1, 2, 3],
#     "feature_entanglement":     ["full", "linear"],
#     "alpha":            [0.1, 0.01],
#     # Ansatze
#     "ansatz":           ["RealAmplitudes", "TwoLocal"],
#     "ansatz_reps":      [1, 2, 3],
#     "ansatz_entanglement":     ["full", "linear"],
#     # Optimiser
#     "optimizer":        ["COBYLA"],
#     "maxiter":          [150],
#     # Learning Rate (SPSA)
#     "learning_rate":    [0.1, 0.01],
#     }

#     grid = GridSearchCV(
#             estimator=vqc,
#             param_grid=param_grid,
#             cv=2,
#             scoring="accuracy",
#             verbose=2
#         )
#     # flatten into a list
#     combos = list(ParameterGrid(param_grid))
#     total  = len(combos)

#     best_score  = -np.inf
#     best_params = None

#     # outer pbar tracks combo index
#     outer = tqdm(
#         combos,
#         desc=f"{dataset_name} grid [0/{total}]",
#         position=position,
#         leave=True,
#         dynamic_ncols=True
#     )

#     for idx, params in enumerate(outer, start=1):
#         # update description to show index
#         outer.set_description(f"{dataset_name} grid [{idx}/{total}]")

#         # prepare a fresh wrapper for this combo
#         vqc = VQCWrapper(
#             n_qubits=n_qubits,
#             bar_desc=f"{dataset_name} combo {idx}/{total}",
#             position=position+1,   # nest its bar underneath
#             loss="cross_entropy",
#             **params
#         )

#         # clear any previous losses/bars
#         vqc.loss_vals = []
#         vqc.pbar      = None

#         # try:
#         #     vqc.fit(X_train, y_train)
#         # except KeyboardInterrupt:
#             # try:
#             #     close_all_bars()
#             # except AttributeError:
#                 # pass

#         # evaluate on hold‑out (or do CV inside here if you like)
#         score = vqc.score(X_test, y_test)

#         if score > best_score:
#             best_score  = score
#             best_params = params

#         # close the inner training bar so it doesn't clutter
#         vqc.pbar.close()

#     outer.close()
#     print(f"\n[{dataset_name}] Best score {best_score:.4f} with params {best_params}")
#     try:
#         grid.fit(X_train, y_train)
#         best = grid.best_estimator_
#     except KeyboardInterrupt:
#         # try:
#         #     close_all_bars()
#         # except AttributeError:
#             # pass
#         print(f"\n\033[91m\n[{dataset_name}] Training interrupted early.\033[0m")  # Red
        
#     finally:
#         # Save loss plot regardless
#         plot_path = save_loss_plot(vqc.loss_vals, dataset_name)
#         print(f"\033[95m\n[{dataset_name}] Final loss plot saved to {plot_path.absolute()}\033[0m")  # Magenta

#         # Score the model with available parameters
#         try:
#             train_acc = best.score(X_train, y_train)
#             test_acc = best.score(X_test, y_test)
#             y_pred = best.predict(X_test)

#             print(f"\n\033[93m[{dataset_name}] Final evaluation:\033[0m")  # Yellow
#             print(f"\n\033[93mBest params: {grid.best_params_}\033[0m")
#             print(f"\n\033[93mBest score: {grid.best_score_:.4f}\033[0m")
#             print(f"\033[93m\nTraining accuracy: {train_acc:.4f}\033[0m")  # Yellow
#             print(f"\033[93mTesting accuracy: {test_acc:.4f}\033[0m")  # Yellow
#             print(f"\033[93m\nClassification report:\n{classification_report(y_test, y_pred, zero_division=0)}\033[0m")  # Yellow

#         except Exception as e:
#             print(f"\033[91m[{dataset_name}] Evaluation failed due to: {e}\033[0m")  # Red

#         minutes, seconds = divmod(time.time() - start_time, 60)
#         print(f"\n[{dataset_name}] Time taken: {minutes:.0f}m {seconds:.1f}s")

