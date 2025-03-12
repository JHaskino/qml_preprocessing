import numpy as np
import pandas as pd
import polars as pl
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from prince import FAMD
from ucimlrepo import fetch_ucirepo


# Schema overrides for reading the CSV file.
SCHEMA_OVERRIDES = { 
    "Gender": pl.Categorical, 
    "Age": pl.Float32, 
    "Height": pl.Float32, 
    "Weight": pl.Float32, 
    "family_history_with_overweight": pl.Categorical, 
    "FAVC": pl.Categorical, 
    "FCVC": pl.Float32, 
    "NCP": pl.Float32, 
    "CAEC": pl.Categorical, 
    "SMOKE": pl.Categorical, 
    "CH2O": pl.Float32, 
    "SCC": pl.Categorical, 
    "FAF": pl.Float32, 
    "TUE": pl.Float32, 
    "CALC": pl.Categorical, 
    "MTRANS": pl.Categorical, 
    "NObeyesdad": pl.Categorical 
}

def transform_binary_columns(df: pl.DataFrame, binary_cols: list[str]) -> pl.DataFrame:
    """Transform 'yes'/'no' columns into booleans."""
    for col in binary_cols:
        df = df.with_columns(
            pl.when(pl.col(col).cast(pl.Utf8).str.to_lowercase() == "yes")
              .then(True)
              .otherwise(False)
              .alias(col)
        )
    return df

def transform_categorical_columns(df: pl.DataFrame, categorical_cols: list[str], mapping: dict) -> pl.DataFrame:
    """Map specific categorical columns to integers based on provided order."""
    for col in categorical_cols:
        df = df.with_columns(
            pl.when(pl.col(col).cast(pl.Utf8) == mapping[col][0]).then(0)
              .when(pl.col(col).cast(pl.Utf8) == mapping[col][1]).then(1)
              .when(pl.col(col).cast(pl.Utf8) == mapping[col][2]).then(2)
              .when(pl.col(col).cast(pl.Utf8) == mapping[col][3]).then(3)
              .cast(pl.Int32)
              .alias(col)
        )
    return df

def transform_transportation(df: pl.DataFrame) -> pl.DataFrame:
    """Transform transportation mode into integer codes."""
    return df.with_columns(
        pl.when(pl.col("MTRANS").cast(pl.Utf8) == "Public_Transportation").then(0)
          .when(pl.col("MTRANS").cast(pl.Utf8) == "Walking").then(1)
          .when(pl.col("MTRANS").cast(pl.Utf8) == "Bike").then(2)
          .when(pl.col("MTRANS").cast(pl.Utf8) == "Automobile").then(3)
          .when(pl.col("MTRANS").cast(pl.Utf8) == "Motorbike").then(4)
          .cast(pl.Int32)
          .alias("MTRANS")
    )

def transform_gender(df: pl.DataFrame) -> pl.DataFrame:
    """Create a boolean column for gender where True indicates 'male'."""
    return df.with_columns(
        pl.when(pl.col("Gender").cast(pl.Utf8).str.to_lowercase() == "male")
          .then(True)
          .otherwise(False)
          .alias("Male")
    )

def round_and_cast_columns(df: pl.DataFrame, cols: list[str], dtype: pl.DataType = pl.Int32) -> pl.DataFrame:
    """Round numeric columns and cast them to the specified type."""
    for col in cols:
        df = df.with_columns(
            pl.col(col).round(2).cast(dtype).alias(col)
        )
    return df

class PreprocessingPipeline1:
    """
    A custom pipeline for loading and preprocessing the dataset to prepare it for FAMD transformation.
    """

    def __init__(
        self,
        file_path: str,
        sample_fraction: float = 0.1,
        n_features: int = 8,
        test_size: float = 0.2,
        random_state: int = 42
    ):
        self.file_path = file_path
        self.sample_fraction = sample_fraction
        self.n_features = n_features
        self.test_size = test_size
        self.random_state = random_state

    def load_data(self):
        """Load the dataset using Polars and apply initial sampling."""
        #self.df = pl.read_csv(self.file_path, schema_overrides=SCHEMA_OVERRIDES)

        '''self.df = pl.read_csv(self.file_path, schema_overrides=SCHEMA_OVERRIDES)
        self.df = self.df.sample(fraction=self.sample_fraction)
        print("Data loaded and sampled.")'''


        dataset = fetch_ucirepo(id=544)
        X = dataset.data.features
        y = dataset.data.targets

        combined_df = X.copy()
        combined_df["NObeyesdad"] = y

        if self.sample_fraction is not None:
            combined_df = combined_df.sample(frac=self.sample_fraction, random_state=42)
        self.df = combined_df

        print("Data loaded and sampled.")

    def transform_data(self):
        """Apply all necessary column transformations."""
        
        binary_cols = ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]
        self.df = transform_binary_columns(self.df, binary_cols)
        print("Binary columns transformed.")

        categorical_mapping = {
            "CAEC": ["no", "Sometimes", "Frequently", "Always"],
            "CALC": ["no", "Sometimes", "Frequently", "Always"],
        }

        self.df = transform_categorical_columns(self.df, ["CAEC", "CALC"], categorical_mapping)
        print("Categorical columns transformed.")

        self.df = transform_transportation(self.df)
        print("Transportation column transformed.")

        self.df = transform_gender(self.df)
        print("Gender column transformed.")

        numeric_cols = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
        self.df = round_and_cast_columns(self.df, numeric_cols)
        
        self.df = round_and_cast_columns(self.df, ["Height"], dtype=pl.Float32)
        print("Numeric columns rounded and cast.")

    def prepare_for_famd(self):
        """Convert to pandas, scale numeric features, and merge with categorical data."""
        df_pd = self.df.to_pandas()
        # Separate labels
        self.labels = df_pd.pop("NObeyesdad")

        # Identify numeric and categorical columns
        num_cols = df_pd.select_dtypes(include=[np.number]).columns
        cat_cols = df_pd.select_dtypes(exclude=[np.number]).columns

        # Standardize numerical features
        scaler = StandardScaler().fit(df_pd[num_cols])
        df_scaled_numeric = pd.DataFrame(scaler.transform(df_pd[num_cols]), columns=num_cols)
        print("Numeric features scaled.")

        # Concatenate with categorical data
        self.df_scaled = pd.concat([df_scaled_numeric, df_pd[cat_cols]], axis=1)
        print("Categorical data concatenated.")
        
    def apply_famd(self):
        """Apply FAMD for dimensionality reduction and normalize the results."""
        famd = FAMD(n_components=self.n_features, random_state=self.random_state)
        transformed_data = famd.fit_transform(self.df_scaled)
        print("FAMD applied.")
        
        # Normalize the transformed data
        minmax_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(transformed_data)
        self.scaled_data = minmax_scaler.transform(transformed_data)
        print("Transformed data normalized.")

    def split_data(self):
        """Perform train-test split on the processed data."""
        X_train, X_test, y_train, y_test = train_test_split(
            self.scaled_data, self.labels, test_size=self.test_size, random_state=self.random_state
        )
        # Ensure labels are numpy arrays
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train.to_numpy() if hasattr(y_train, "to_numpy") else y_train
        self.y_test = y_test.to_numpy() if hasattr(y_test, "to_numpy") else y_test
        print("Data split complete.")

    def run_pipeline(self):
        """Execute all steps in the preprocessing pipeline."""
        self.load_data()
        self.transform_data()
        self.prepare_for_famd()
        self.apply_famd()
        self.split_data()
        return self.X_train, self.X_test, self.y_train, self.y_test, self.n_features


class PreprocessingPipeline:
    """
    Pipeline for loading and preprocessing the dataset.
    This module focuses solely on dataset-specific transformations.
    """
    def __init__(self, file_path: str, sample_fraction: float = 0.1):
        self.file_path = file_path
        self.sample_fraction = sample_fraction

    '''    def load_data(self):
            self.df = pl.read_csv(self.file_path, schema_overrides=SCHEMA_OVERRIDES)
            self.df = self.df.sample(fraction=self.sample_fraction)
            print("Data loaded and sampled.")'''
    def load_data(self):
        """Load the dataset using Polars and apply initial sampling."""
        dataset = fetch_ucirepo(id=544)
        X = dataset.data.features
        print(X)
        y = dataset.data.targets
        print(y)
        # Convert pandas DataFrames to polars
        combined_df = pl.from_pandas(X)
        target_values = y.squeeze().tolist()
        combined_df = combined_df.with_columns(pl.Series(name="NObeyesdad", values=target_values).cast(pl.Utf8))

        if self.sample_fraction is not None:
            combined_df = combined_df.sample(fraction=self.sample_fraction, seed=42)
        self.df = combined_df

        print("Data loaded and sampled.")

    def transform_data(self):

        binary_cols = ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]
        self.df = transform_binary_columns(self.df, binary_cols)
        print("Binary columns transformed.")

        categorical_mapping = {
            "CAEC": ["no", "Sometimes", "Frequently", "Always"],
            "CALC": ["no", "Sometimes", "Frequently", "Always"],
        }
        self.df = transform_categorical_columns(self.df, ["CAEC", "CALC"], categorical_mapping)
        print("Categorical columns transformed.")
        #self.df = transform_transportation(self.df)
        #print("Transportation column transformed.")
        #self.df = transform_gender(self.df)
        #print("Gender column transformed.")
        numeric_cols = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
        self.df = round_and_cast_columns(self.df, numeric_cols)
        self.df = round_and_cast_columns(self.df, ["Height"], dtype=pl.Float32)
        
        print("Numeric columns rounded and cast.")

    def run_pipeline(self) -> pl.DataFrame:
        self.load_data()
        self.transform_data()
        return self.df