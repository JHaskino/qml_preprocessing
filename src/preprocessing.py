import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from prince import FAMD

# Schema overrides for reading the CSV file with polars.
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

def load_and_preprocess_data(
    file_path: str,
    sample_fraction: float = 0.1,
    n_features: int = 10,
    test_size: float = 0.5,
    random_state: int = 42
):
    """
    Load the dataset, apply preprocessing and transformation,
    and perform a train/test split.
    """
    print("Loading dataset...")
    df = pl.read_csv(file_path, schema_overrides=SCHEMA_OVERRIDES)
    print(f"Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.")
    
    print(f"Sampling {sample_fraction*100}% of the dataset...")
    df = df.sample(fraction=sample_fraction)
    print(f"Sampled dataset contains {df.shape[0]} rows.")
    
    # Apply transformations
    print("Transforming binary columns...")
    binary_cols = ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]
    #df = transform_binary_columns(df, binary_cols)
    
    print("Transforming categorical columns...")
    categorical_mapping = {
        "CAEC": ["no", "Sometimes", "Frequently", "Always"],
        "CALC": ["no", "Sometimes", "Frequently", "Always"],
    }
    #df = transform_categorical_columns(df, ["CAEC", "CALC"], categorical_mapping)
    
    print("Transforming transportation column...")
    #df = transform_transportation(df)
    
    print("Transforming gender column...")
    #df = transform_gender(df)
    
    print("Rounding and casting numeric columns...")
    numeric_cols = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
    df = round_and_cast_columns(df, numeric_cols)
    df = round_and_cast_columns(df, ["Height"], dtype=pl.Float32)
    
    print("Converting to pandas DataFrame for FAMD processing...")
    df_pd = df.to_pandas()
    labels = df_pd.pop("NObeyesdad")
    
    print("Scaling numeric features...")
    num_cols = df_pd.select_dtypes(include=[np.number]).columns
    cat_cols = df_pd.select_dtypes(exclude=[np.number]).columns
    scaler = StandardScaler().fit(df_pd[num_cols])
    df_scaled_numeric = pd.DataFrame(scaler.transform(df_pd[num_cols]), columns=num_cols)
    df_scaled = pd.concat([df_scaled_numeric, df_pd[cat_cols]], axis=1)
    
    print("Applying FAMD for dimensionality reduction...")
    famd = FAMD(n_components=n_features, random_state=random_state)
    transformed_data = famd.fit_transform(df_scaled)
    
    print("Normalizing the transformed features...")
    minmax_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(transformed_data)
    scaled_data = minmax_scaler.transform(transformed_data)
    
    print("Splitting the dataset into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        scaled_data, labels, test_size=test_size, random_state=random_state
    )
    print("Data split complete.")
    
    return X_train, X_test, y_train, y_test, n_features
