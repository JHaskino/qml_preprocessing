import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from prince import FAMD

class DataTransformer:
    """
    A class for performing feature transformation with FAMD and splitting the dataset.
    The target column is specified in the configuration so that this module works
    with any preprocessed dataset.
    """
    def __init__(self, target_column: str, n_components: int = 8, n_iterations: int = 10, test_size: float = 0.2):
        self.target_column = target_column
        self.n_components = n_components
        self.n_iterations = n_iterations
        self.test_size = test_size

    def transform_features(self, df: pd.DataFrame):
        """
        Separates the target column, scales numerical features, concatenates categorical features,
        applies FAMD for dimensionality reduction, and normalizes the output.
        """
        df = df.copy()
        # Separate the target column using the name from config
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in the DataFrame")
        labels = df.pop(self.target_column)
        
        # Identify numeric and categorical columns
        num_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = df.select_dtypes(exclude=[np.number]).columns

        # Standardize numeric features
        scaler = StandardScaler().fit(df[num_cols])
        df_scaled_numeric = pd.DataFrame(scaler.transform(df[num_cols]), columns=num_cols)
        
        # Concatenate with categorical columns
        df_scaled = pd.concat([df_scaled_numeric, df[cat_cols]], axis=1)

        # Apply FAMD transformation
        famd = FAMD(n_components=self.n_components, n_iter=self.n_iterations)
        transformed_data = famd.fit_transform(df_scaled)
        
        # Normalize the transformed data
        minmax_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(transformed_data)
        scaled_data = minmax_scaler.transform(transformed_data)
        return scaled_data, labels

    def split_data(self, scaled_data: np.ndarray, labels: pd.Series):
        """
        Splits the transformed features and target into training and test sets.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            scaled_data, labels, test_size=self.test_size
        )
        # Convert labels to numpy arrays if needed
        y_train = y_train.to_numpy() if hasattr(y_train, "to_numpy") else y_train
        y_test = y_test.to_numpy() if hasattr(y_test, "to_numpy") else y_test
        return X_train, X_test, y_train, y_test
