import polars as pl

def transform_binary_columns(df: pl.DataFrame, binary_cols: list[str]) -> pl.DataFrame:
    """
    Transform columns containing 'yes'/'no' values into boolean True/False values.
    
    Args:
        df (pl.Dataframe): Input dataframe
        binary_cols (list[str]): List of column names containing binary yes/no values
        
    Returns:
        pl.Dataframe: Dataframe with transformed binary columns
    """
    for col in binary_cols:
        print(df[col].shape[0])
        df = df.with_columns(
            pl.when(pl.col(col).cast(pl.Utf8).str.to_lowercase() == "yes")
            .then(True)
            .otherwise(False)
            .alias(col)
        )
        print(df[col].value_counts())
    return df

def transform_categorical_columns(df: pl.DataFrame, categorical_cols: list[str], mapping: dict) -> pl.DataFrame:
    """
    Transform categorical columns into integer values based on provided mapping.
    
    Args:
        df (pl.Dataframe): Input dataframe
        categorical_cols (list[str]): List of categorical column names to transform
        mapping (dict): Dictionary containing mapping of categorical values to integers.
        Each key should be a column name, and value should be a list of 
        4 categories in order of desired mapping (0-3)
        
    Returns:
        pl.Dataframe: Dataframe with transformed categorical columns
    """
    for col in categorical_cols:
        df = df.with_columns(
            pl.when(pl.col(col).cast(pl.Utf8) == mapping[col][0]).then(0)
            .when(pl.col(col).cast(pl.Utf8) == mapping[col][1]).then(1)
            .when(pl.col(col).cast(pl.Utf8) == mapping[col][2]).then(2)
            .when(pl.col(col).cast(pl.Utf8) == mapping[col][3]).then(3)
            .cast(pl.Int32)
            .alias(col)
        )
        print(df[col].value_counts())
    return df

def transform_transportation(df: pl.DataFrame) -> pl.DataFrame:
    """
    Transform transportation mode column into integer values.
    
    Mapping:
        0: Public_Transportation
        1: Walking
        2: Bike
        3: Automobile
        4: Motorbike
    
    Args:
        df (pl.Dataframe): Input dataframe containing 'MTRANS' column
        
    Returns:
        pl.Dataframe: Dataframe with transformed MTRANS column
    """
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
    """
    Transform gender column into a boolean 'Male' column.
    
    Args:
        df (pl.Dataframe): Input dataframe containing 'Gender' column
        
    Returns:
        pl.Dataframe: Dataframe with new 'Male' boolean column
    """
    return df.with_columns(
        pl.when(pl.col("Gender").cast(pl.Utf8).str.to_lowercase() == "male")
        .then(True)
        .otherwise(False)
        .alias("Male")
    )

def round_and_cast_columns(df: pl.DataFrame, cols: list[str], dtype: pl.DataType = pl.Int32) -> pl.DataFrame:
    """
    Round numeric columns to specified precision and cast to specified dtype.
    
    Args:
        df (pl.Dataframe): Input Dataframe
        cols (list[str]): List of column names to transform
        dtype (pl.DataType, optional): Target data type. Defaults to pl.Int32
        
    Returns:
        pl.Dataframe: Dataframe with rounded and cast columns
    """
    for col in cols:
        df = df.with_columns(
            pl.col(col).round(2).cast(dtype).alias(col)
        )
        print(df[col].value_counts())
    return df
