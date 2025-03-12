from src.pipeline import PreprocessingPipeline
from src.experiments import run_vqc_experiment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import json
import yaml
import time
from qiskit_machine_learning.algorithms.classifiers import VQC
from src.parse_config import unpack_experiments
from src.transformer import DataTransformer


'''
def run_classical_experiment(X_train, X_test, y_train, y_test):
    Run a conventional classifier (Logistic Regression in this example)
    on the preprocessed dataset.
    """
    Returns:
        Tuple of (train_accuracy, test_accuracy)
    """
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    train_accuracy = clf.score(X_train, y_train)
    test_accuracy = clf.score(X_test, y_test)
    return train_accuracy, test_accuracy

def run_decision_tree_experiment(X_train, X_test, y_train, y_test):
    """
    Run a Decision Tree classifier on the preprocessed dataset.
    
    Returns:
        Tuple of (train_accuracy, test_accuracy)
    """
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)
    train_accuracy = clf.score(X_train, y_train)
    test_accuracy = clf.score(X_test, y_test)
    return train_accuracy, test_accuracy

'''

def run_experiments(experiments, X_train, X_test, y_train, y_test):
    """
    Loop through the experiments, build a VQC for each configuration,
    train and evaluate the model, and then return the results.
    """
    results = []
    for idx, exp_config in enumerate(experiments):
        print(f"Experiment {idx + 1} of {len(experiments)}")

        start_time = time.time()
        vqc = VQC(
            feature_map=exp_config["feature_map"],
            ansatz=exp_config["ansatz"],
            optimizer=exp_config["optimizer"],
            loss=exp_config["loss"]
        )
        print("Fitting VQC")
        vqc.fit(X_train, y_train)
        print("Scoring VQC")
        train_acc = vqc.score(X_train, y_train)
        test_acc = vqc.score(X_test, y_test)

        y_pred = vqc.predict(X_test)
        
        print(accuracy_score(y_test, y_pred))
        print(classification_report(y_test, y_pred))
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

'''def main():
    # Load experiment configurations from YAML file
    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)

    # Prepare the dataset using the custom preprocessing pipeline (FAMD based)
    dataset_config = config["dataset"]
    pipeline = PreprocessingPipeline(
        file_path=dataset_config["file_path"],
        sample_fraction=dataset_config.get("sample_fraction", 0.1),
        n_features=8,  # Default value; adjust as needed
        test_size=dataset_config.get("test_size", 0.2)
    )
    X_train, X_test, y_train, y_test, n_features = pipeline.run_pipeline()
    
    # Unpack experiment configurations into a list of VQC configurations
    experiments = unpack_experiments(config["experiments"], n_features)
    
    # Run each experiment sequentially
    results = run_experiments(experiments, X_train, X_test, y_train, y_test)
    
    # Print out the results for each experiment
    for res in results:
        print(f"Experiment {res['experiment']}: Train Accuracy = {res['train_accuracy']:.4f}, "f"Test Accuracy = {res['test_accuracy']:.4f}")'''

def main():
    # Load configuration from YAML file
    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)
    
    dataset_config = config["dataset"]
    n_features = dataset_config.get("n_components", 8)
    n_iterations = dataset_config.get("n_iterations", 10)
    # Run the preprocessing pipeline
    pipeline = PreprocessingPipeline(
        file_path=dataset_config["file_path"],
        sample_fraction=dataset_config.get("sample_fraction", 0.1)
    )
    preprocessed_polars_df = pipeline.run_pipeline()
    # Convert the Polars DataFrame to a pandas DataFrame for FAMD processing
    preprocessed_df = preprocessed_polars_df.to_pandas()
    
    # Create a DataTransformer instance using the target column defined in the config
    target_column = dataset_config["target_column"]
    transformer = DataTransformer(
        target_column=target_column,
        n_components=n_features,
        n_iterations=n_iterations,
        test_size=dataset_config.get("test_size", 0.2)
    )
    # Transform features using FAMD and perform train-test split
    scaled_data, labels = transformer.transform_features(preprocessed_df)
    X_train, X_test, y_train, y_test = transformer.split_data(scaled_data, labels)
    

    # Unpack experiment configurations into a list of VQC configurations
    experiments = unpack_experiments(config["experiments"], n_features)

    # Run each experiment sequentially
    results = run_experiments(experiments, X_train, X_test, y_train, y_test)

    # Generate a timestamp for the results filename
    timestamp = time.strftime("%Y%m%d%H%M")

    # Write results to a JSON file with a timestamp in the filename
    results_filename = f"results/experiment_results_{timestamp}.json"
    with open(results_filename, "w") as result_file:
        json.dump(results, result_file, indent=4)

    # Print out the results for each experiment
    for res in results:
        print(f"Experiment {res['experiment']}: Train Accuracy = {res['train_accuracy']:.4f}, "f"Test Accuracy = {res['test_accuracy']:.4f}")



if __name__ == "__main__":
    main()
