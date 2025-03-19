import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from prince import FAMD
from ucimlrepo import fetch_ucirepo


class PreprocessingPipeline:
    def __init__(self, sample_fraction: float = 0.1, test_size: float = 0.2, n_features: int = 16, n_iter: int = 20):
        self.sample_fraction = sample_fraction
        self.test_size = test_size
        self.n_features = n_features
        self.n_iter = n_iter

    def load_data(self):
        """Load the dataset using pandas and apply initial sampling."""
        dataset = fetch_ucirepo(id=544)
        X = dataset.data.features
        y = dataset.data.targets
        
        # Combine features and target into a single DataFrame
        combined_df = X.copy()
        combined_df["NObeyesdad"] = y.squeeze()

        if self.sample_fraction is not None:
            print(f"sample fraction: {self.sample_fraction}")
            combined_df = combined_df.sample(frac=self.sample_fraction, random_state=42)
        
        # Round numeric columns
        self.numeric_cols = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
        for col in self.numeric_cols:
            combined_df[col] = combined_df[col].round(2).astype('int32')
        
        combined_df["Height"] = combined_df["Height"].round(2).astype('float32')

        self.df = combined_df
        print("Data loaded and sampled.")

    def transform_data(self):
        # Extract the target column before manipulating the DataFrame
        labels = self.df["NObeyesdad"]
        # Remove the target column from the DataFrame
        df_features = self.df.drop(columns=["NObeyesdad"])
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(df_features, labels, test_size=self.test_size, random_state=42)
        print("data split")
        num_cols = X_train.select_dtypes(include=[np.number]).columns
        cat_cols = X_train.select_dtypes(exclude=[np.number]).columns

        # Ensure consistent indexing
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)

        # Standardize numeric features
        scaler = StandardScaler().fit(X_train[num_cols])
        X_train_scaled_numeric = pd.DataFrame(scaler.transform(X_train[num_cols]), columns=num_cols, index=X_train.index)
        X_test_scaled_numeric = pd.DataFrame(scaler.transform(X_test[num_cols]), columns=num_cols, index=X_test.index)

        # Debug: Check row counts before concatenation
        print("X_train_scaled_numeric shape:", X_train_scaled_numeric.shape)
        print("X_train[cat_cols] shape:", X_train[cat_cols].shape)

        # Concatenate with categorical columns
        X_train_scaled = pd.concat([X_train_scaled_numeric, X_train[cat_cols].reset_index(drop=True)], axis=1)
        X_test_scaled = pd.concat([X_test_scaled_numeric, X_test[cat_cols].reset_index(drop=True)], axis=1)

        print("Final X_train_scaled shape:", X_train_scaled.shape)
        print("Final X_test_scaled shape:", X_test_scaled.shape)

        print("data scaled")
        famd = FAMD(n_components=self.n_features, n_iter=self.n_iter, random_state=42)
        famd_X_train = famd.fit_transform(X_train_scaled)
        famd_X_test = famd.transform(X_test_scaled)

        print("famd applied")
        self.X_train = famd_X_train.astype(np.float64)
        self.X_test = famd_X_test.astype(np.float64)
        self.y_train = y_train.to_numpy()
        self.y_test = y_test.to_numpy()

    def run_pipeline(self):
        self.load_data()
        self.transform_data()
        return self.X_train, self.X_test, self.y_train, self.y_test
