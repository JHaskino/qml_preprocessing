import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.model_selection import train_test_split
from prince import FAMD
from ucimlrepo import fetch_ucirepo
from pathlib import Path


from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

def preprocess_iris_data(test_size=0.2, random_state=42, n_components=3):
    # Load the Iris dataset
    X, y = load_iris(return_X_y=True)

    # Split the dataset into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                        test_size=test_size, 
                                                        random_state=random_state)
    
    # Convert numpy arrays to DataFrames/Series and reset indexes
    df_train = pd.DataFrame(X_train).reset_index(drop=True)
    df_test  = pd.DataFrame(X_test).reset_index(drop=True)
    y_train  = pd.Series(y_train).reset_index(drop=True)
    y_test   = pd.Series(y_test).reset_index(drop=True)
    
    # Fit a StandardScaler on the training data and transform both sets
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(df_train)
    X_test_scaled  = scaler.transform(df_test)
    # Apply PCA: fit on training data then transform both training and test data
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca  = pca.transform(X_test_scaled)
    
    # Print the explained variance of each PCA component
    explained_variance = pca.explained_variance_ratio_
    for i, variance in enumerate(explained_variance):
        print(f"Explained variance of PCA component {i + 1}: {variance:.4f}")

    print(explained_variance.sum())
    # Normalize the PCA-transformed data with L2 norm
    normalizer = Normalizer(norm='l2')
    X_train_normalized = normalizer.transform(X_train_pca)
    X_test_normalized  = normalizer.transform(X_test_pca)
    
    return X_train_normalized, X_test_normalized, y_train.to_numpy(), y_test.to_numpy()



class PreprocessingPipeline:
    def __init__(self, sample_fraction:float=0.9, test_size:float=0.2, n_features:int=32, n_iter:int=1, engine:str="sklearn", csv_path:Path=None):
        self.sample_fraction = sample_fraction
        self.test_size = test_size
        self.n_features = n_features
        self.n_iter = n_iter
        self.csv_path = csv_path
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.famd = None
        self.df = None
        self.categorical_cols = ["FCVC", "NCP", "CH2O", "FAF", "TUE"]
        self.engine = engine

    def load_data(self):
        """Load and sample the dataset"""
        if self.csv_path is not None:
            # Load data from CSV file
            combined_df = pd.read_csv(self.csv_path)
        else:
            print("Fetching dataset from UCI repository")
            # Fetch dataset from UCI repository
            dataset = fetch_ucirepo(id=544)
            X = dataset.data.features
            y = dataset.data.targets
            # Combine features and target into a single dataframe
            combined_df = X.copy()
            combined_df["NObeyesdad"] = y.squeeze()
        

        # Drop duplicated rows in the dataset
        combined_df = combined_df.drop_duplicates()
        
        sampled_df = combined_df.sample(frac=self.sample_fraction, random_state=123)
        
        # Convert categorical columns in numerical format to category type
        sampled_df[self.categorical_cols] = sampled_df[self.categorical_cols].round().astype('category')

        # Round and cast numeric columns
        sampled_df["Age"] = sampled_df["Age"].round(2).astype('int32')
        sampled_df["Height"] = sampled_df["Height"].round(2).astype('float32')

        self.df = sampled_df
        #print("Data loaded and sampled")
        return self.df

    def transform_data(self):

        # Define the target column
        labels = self.df["NObeyesdad"]

        # Remove the target column from the DataFrame
        df_features = self.df.drop(columns=["NObeyesdad"])
        
        # Define numeric and categorical columns
        num_cols = df_features.select_dtypes(include=[np.number]).columns
        cat_cols = df_features.select_dtypes(exclude=[np.number]).columns
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(df_features, labels, test_size=self.test_size, random_state=42)
        #print("Data split")

        # Ensure consistent indexing
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)

        # Standardize numeric features
        scaler = StandardScaler().fit(X_train[num_cols])
        X_train_scaled_numeric = pd.DataFrame(scaler.transform(X_train[num_cols]), columns=num_cols, index=X_train.index)
        X_test_scaled_numeric = pd.DataFrame(scaler.transform(X_test[num_cols]), columns=num_cols, index=X_test.index)

        # Join back with categorical columns
        X_train_scaled = pd.concat([X_train_scaled_numeric, X_train[cat_cols].reset_index(drop=True)], axis=1)
        X_test_scaled = pd.concat([X_test_scaled_numeric, X_test[cat_cols].reset_index(drop=True)], axis=1)

        #print("Data scaled")
        
        # Apply FAMD
        famd = FAMD(n_components=self.n_features, n_iter=self.n_iter, random_state=42, engine=self.engine)
        famd_X_train = famd.fit_transform(X_train_scaled)
        self.famd = famd
        famd_X_test = famd.transform(X_test_scaled)

        #print("FAMD applied")

        # Convert FAMD output to numpy arrays
        X_train_array = famd_X_train.astype(np.float64)
        X_test_array = famd_X_test.astype(np.float64)

        # Apply L2 normalization (row-wise) to prepare the data for amplitude encoding
        normalizer = Normalizer(norm='l2')
        self.X_train = normalizer.transform(X_train_array)
        self.X_test = normalizer.transform(X_test_array)
        self.y_train = y_train.to_numpy()
        self.y_test = y_test.to_numpy()

        return self.X_train, self.X_test, self.y_train, self.y_test, self.famd

    def run_pipeline(self):
        """Loads, samples, splits, scales and performs FAMD on the dataset
        
        Args:
            csv_path: Path to CSV file if data_source is "csv"
        """
        self.load_data()
        self.transform_data()
        print("Pipeline complete")
        return self.X_train, self.X_test, self.y_train, self.y_test, self.famd
