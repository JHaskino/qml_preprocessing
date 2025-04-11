import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer




def obesity_pipeline_basic():
    categorical_cols = [
    'Gender', 'family_history_with_overweight', 'FAVC', 'FCVC', 'NCP', 'CAEC',
    'SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE', 'CALC', 'MTRANS'
]

    numerical_cols = ['Age', 'Height', 'Weight']

    obesity_df = pd.read_csv('data/obesity_data.csv').drop_duplicates()

    cols_to_round = ['FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
    obesity_df[cols_to_round] = obesity_df[cols_to_round].round().astype('int32')
    obesity_df['Height'] *= 100  # Convert to cm
    obesity_df[numerical_cols] = obesity_df[numerical_cols].round(1).astype('float32')

    obesity_df[categorical_cols + ['NObeyesdad']] = obesity_df[categorical_cols + ['NObeyesdad']].astype('category')

    encoder = OrdinalEncoder()
    obesity_df[categorical_cols] = encoder.fit_transform(obesity_df[categorical_cols])
    obesity_df[categorical_cols] = obesity_df[categorical_cols].astype('int32').astype('category')

    X = obesity_df.drop(columns=['NObeyesdad'])
    y = obesity_df['NObeyesdad']

    X_train_init, X_test_init, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_init[numerical_cols]), columns=numerical_cols, index=X_train_init.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_init[numerical_cols]), columns=numerical_cols, index=X_test_init.index)

    X_train = pd.concat([X_train_scaled, X_train_init[categorical_cols]], axis=1)
    X_test = pd.concat([X_test_scaled, X_test_init[categorical_cols]], axis=1)



def obesity_pipeline_transformer():
    # Define columns
    categorical_cols = [
        'Gender', 'family_history_with_overweight', 'FAVC', 'FCVC', 'NCP', 'CAEC',
        'SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE', 'CALC', 'MTRANS'
    ]

    numerical_cols = ['Age', 'Height', 'Weight']
    cols_to_round = ['FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']

    # Load data
    obesity_df = pd.read_csv('data/obesity_data.csv').drop_duplicates()

    # Separate the rounding transformation for categorical columns
    obesity_df[cols_to_round] = obesity_df[cols_to_round].round().astype('int32')

    # Preprocessing function for numerical features
    def transform_numerical(X):
        X = X.copy()
        X['Height'] = X['Height'] * 100  # Convert height to cm
        X = X.round(1)
        return X

    # Pipelines
    numerical_pipeline = Pipeline([
        ('custom_transform', FunctionTransformer(transform_numerical)),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('encoder', OrdinalEncoder())
    ])

    # Create preprocessor
    preprocessor = ColumnTransformer([
        ('num', numerical_pipeline, numerical_cols),
        ('cat', categorical_pipeline, categorical_cols)
    ])

    # Define features and target
    X = obesity_df.drop(columns=['NObeyesdad'])
    y = obesity_df['NObeyesdad']

    # Split the data
    X_train_init, X_test_init, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )


    # Apply preprocessing pipeline and convert back to DataFrame
    X_train = pd.DataFrame(
        preprocessor.fit_transform(X_train_init),
        columns=X.columns,  # Combine column names in order
        index=X_train_init.index  # Preserve original index
    )

    X_test = pd.DataFrame(
        preprocessor.transform(X_test_init),
        columns=X.columns,  # Same columns as training data
        index=X_test_init.index  # Preserve original index
    )

    # Convert categorical columns back to category dtype
    for col in categorical_cols:
        X_train[col] = X_train[col].astype('int32').astype('category')
        X_test[col] = X_test[col].astype('int32').astype('category')
