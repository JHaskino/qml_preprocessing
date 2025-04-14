import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer



def titanic_surv_pipeline_basic():

    # Define feature groups
    numerical_cols = ['Age', 'Fare']
    categorical_cols = ['SibSp', 'Parch', 'FamilySize', 'Sex', 'Embarked', 'Pclass', 'Title']

    # Load dataset
    df = pd.read_csv('data/titanic_dataset.csv')

    # Extract title from Name
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)

    # Create FamilySize feature
    df['FamilySize'] = df['SibSp'] + df['Parch']

    # Impute missing Age values based on Sex and SibSp group medians
    df['Age'] = df['Age'].fillna(df.groupby(['Sex', 'SibSp'], observed=True)['Age'].transform('median'))

    # Drop rows with remaining missing values in important features
    df = df.dropna(subset=['Age', 'Embarked'])

    # Map rare titles to common ones to reduce sparsity
    title_remap = {
        'Capt': 'Mr', 'Col': 'Mr', 'Countess': 'Miss', 'Don': 'Mr',
        'Dr': 'Dr', 'Jonkheer': 'Mr', 'Lady': 'Mrs', 'Major': 'Mr',
        'Master': 'Master', 'Miss': 'Miss', 'Mlle': 'Miss', 'Mme': 'Mrs',
        'Mr': 'Mr', 'Mrs': 'Mrs', 'Ms': 'Miss', 'Rev': 'Mr', 'Sir': 'Mr'
    }
    df['Title'] = df['Title'].map(title_remap)

    # Encode categorical features using OrdinalEncoder
    encoder = OrdinalEncoder()
    df[categorical_cols] = encoder.fit_transform(df[categorical_cols])

    # Cast categorical columns to categorical dtype
    df[categorical_cols] = df[categorical_cols].astype('int').astype('category')

    # Drop unused columns
    df.drop(columns=['Cabin', 'Ticket', 'PassengerId', 'Name'], inplace=True)

    # Split features and target
    X = df.drop('Survived', axis=1)
    y = df['Survived']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=41)

    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train[numerical_cols]), columns=numerical_cols, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test[numerical_cols]), columns=numerical_cols, index=X_test.index)

    # Combine scaled numericals with unscaled categoricals
    X_train = pd.concat([X_train_scaled, X_train[categorical_cols]], axis=1)
    X_test = pd.concat([X_test_scaled, X_test[categorical_cols]], axis=1)

    # Optionally focus on most important features
    surv_important_cols = ['Fare', 'Age', 'Sex', 'Title']
    X_train = X_train[surv_important_cols]
    X_test = X_test[surv_important_cols]


def titanic_class_pipeline_basic():

    # Define feature groups
    numerical_cols = ['Age', 'Fare']
    categorical_cols = ['SibSp', 'Parch', 'FamilySize', 'Sex', 'Embarked', 'Survived', 'Title']

    # Load dataset
    df = pd.read_csv('data/titanic_dataset.csv')

    # Extract title from Name
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)

    # Create FamilySize feature
    df['FamilySize'] = df['SibSp'] + df['Parch']

    # Impute missing Age values based on Sex and SibSp group medians
    df['Age'] = df['Age'].fillna(df.groupby(['Sex', 'SibSp'], observed=True)['Age'].transform('median'))

    # Drop rows with remaining missing values in important features
    df = df.dropna(subset=['Age', 'Embarked'])

    # Map rare titles to common ones to reduce sparsity
    title_remap = {
        'Capt': 'Mr', 'Col': 'Mr', 'Countess': 'Miss', 'Don': 'Mr',
        'Dr': 'Dr', 'Jonkheer': 'Mr', 'Lady': 'Mrs', 'Major': 'Mr',
        'Master': 'Master', 'Miss': 'Miss', 'Mlle': 'Miss', 'Mme': 'Mrs',
        'Mr': 'Mr', 'Mrs': 'Mrs', 'Ms': 'Miss', 'Rev': 'Mr', 'Sir': 'Mr'
    }
    df['Title'] = df['Title'].map(title_remap)

    # Encode categorical features using OrdinalEncoder
    encoder = OrdinalEncoder()
    df[categorical_cols] = encoder.fit_transform(df[categorical_cols])

    # Cast categorical columns to categorical dtype
    df[categorical_cols] = df[categorical_cols].astype('int').astype('category')

    # Drop unused columns
    df.drop(columns=['Cabin', 'Ticket', 'PassengerId', 'Name'], inplace=True)

    # Split features and target
    X = df.drop('Pclass', axis=1)
    y = df['Pclass']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=41)

    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train[numerical_cols]), columns=numerical_cols, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test[numerical_cols]), columns=numerical_cols, index=X_test.index)

    # Combine scaled numericals with unscaled categoricals
    X_train = pd.concat([X_train_scaled, X_train[categorical_cols]], axis=1)
    X_test = pd.concat([X_test_scaled, X_test[categorical_cols]], axis=1)

    # Optionally focus on most important features
    class_important_cols = ['Fare', 'Age', 'FamilySize']
    X_train = X_train[class_important_cols]
    X_test = X_test[class_important_cols]




def titanic_surv_pipeline_transformer():
    # Load data
    titanic_df = pd.read_csv('data/titanic_dataset.csv')

    # Extract title from Name
    titanic_df['Title'] = titanic_df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)

    # Create FamilySize feature
    titanic_df['FamilySize'] = titanic_df['SibSp'] + titanic_df['Parch']

    # Impute missing Age values using Sex + SibSp group medians
    titanic_df['Age'] = titanic_df['Age'].fillna(
        titanic_df.groupby(['Sex', 'SibSp'], observed=True)['Age'].transform('median')
    )

    # Drop rows with missing Embarked
    titanic_df = titanic_df.dropna(subset=['Age', 'Embarked'])

    # Title remapping (consolidate rare titles)
    title_remap = {
        'Capt': 'Mr', 'Col': 'Mr', 'Countess': 'Miss', 'Don': 'Mr', 'Dr': 'Dr',
        'Jonkheer': 'Mr', 'Lady': 'Mrs', 'Major': 'Mr', 'Master': 'Master',
        'Miss': 'Miss', 'Mlle': 'Miss', 'Mme': 'Mrs', 'Mr': 'Mr',
        'Mrs': 'Mrs', 'Ms': 'Miss', 'Rev': 'Mr', 'Sir': 'Mr'
    }
    titanic_df['Title'] = titanic_df['Title'].map(title_remap)

    # Drop irrelevant columns
    titanic_df.drop(columns=['Cabin', 'Ticket', 'PassengerId', 'Name'], inplace=True)

    # Define columns
    numerical_cols = ['Age', 'Fare']
    categorical_cols = ['SibSp', 'Parch', 'FamilySize', 'Sex', 'Embarked', 'Pclass', 'Title']
    target_col = 'Survived'

    # Optional: Custom transformations for numerical features
    def transform_numerical(X):
        X = X.copy()
        return X.round(1)

    numerical_pipeline = Pipeline([
        ('custom_transform', FunctionTransformer(transform_numerical)),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('encoder', OrdinalEncoder())
    ])

    # Create preprocessing pipeline
    preprocessor = ColumnTransformer([
        ('num', numerical_pipeline, numerical_cols),
        ('cat', categorical_pipeline, categorical_cols)
    ])

    # Define features and target
    X = titanic_df.drop(columns=[target_col])
    y = titanic_df[target_col]

    # Split data
    X_train_init, X_test_init, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=41, stratify=y
    )

    # Apply preprocessing and restore DataFrame structure
    X_train = pd.DataFrame(
        preprocessor.fit_transform(X_train_init),
        columns=numerical_cols + categorical_cols,
        index=X_train_init.index
    )

    X_test = pd.DataFrame(
        preprocessor.transform(X_test_init),
        columns=numerical_cols + categorical_cols,
        index=X_test_init.index
    )

    # Convert encoded categorical columns back to category dtype
    for col in categorical_cols:
        X_train[col] = X_train[col].astype('int32').astype('category')
        X_test[col] = X_test[col].astype('int32').astype('category')

    # Optionally focus on most important features
    surv_important_cols = ['Fare', 'Age', 'Sex', 'Title']
    X_train = X_train[surv_important_cols]
    X_test = X_test[surv_important_cols]





def titanic_class_pipeline_transformer():
    # Load data
    titanic_df = pd.read_csv('data/titanic_dataset.csv')

    # Extract title from Name
    titanic_df['Title'] = titanic_df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)

    # Create FamilySize feature
    titanic_df['FamilySize'] = titanic_df['SibSp'] + titanic_df['Parch']

    # Impute missing Age values using Sex + SibSp group medians
    titanic_df['Age'] = titanic_df['Age'].fillna(
        titanic_df.groupby(['Sex', 'SibSp'], observed=True)['Age'].transform('median')
    )

    # Drop rows with missing Embarked
    titanic_df = titanic_df.dropna(subset=['Age', 'Embarked'])

    # Title remapping (consolidate rare titles)
    title_remap = {
        'Capt': 'Mr', 'Col': 'Mr', 'Countess': 'Miss', 'Don': 'Mr', 'Dr': 'Dr',
        'Jonkheer': 'Mr', 'Lady': 'Mrs', 'Major': 'Mr', 'Master': 'Master',
        'Miss': 'Miss', 'Mlle': 'Miss', 'Mme': 'Mrs', 'Mr': 'Mr',
        'Mrs': 'Mrs', 'Ms': 'Miss', 'Rev': 'Mr', 'Sir': 'Mr'
    }
    titanic_df['Title'] = titanic_df['Title'].map(title_remap)

    # Drop irrelevant columns
    titanic_df.drop(columns=['Cabin', 'Ticket', 'PassengerId', 'Name'], inplace=True)

    # Define columns
    numerical_cols = ['Age', 'Fare']
    categorical_cols = ['SibSp', 'Parch', 'FamilySize', 'Sex', 'Embarked', 'Pclass', 'Title']
    target_col = 'Pclass'

    # Optional: Custom transformations for numerical features
    def transform_numerical(X):
        X = X.copy()
        return X.round(1)

    numerical_pipeline = Pipeline([
        ('custom_transform', FunctionTransformer(transform_numerical)),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('encoder', OrdinalEncoder())
    ])

    # Create preprocessing pipeline
    preprocessor = ColumnTransformer([
        ('num', numerical_pipeline, numerical_cols),
        ('cat', categorical_pipeline, categorical_cols)
    ])

    # Define features and target
    X = titanic_df.drop(columns=[target_col])
    y = titanic_df[target_col]

    # Split data
    X_train_init, X_test_init, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=41, stratify=y
    )

    # Apply preprocessing and restore DataFrame structure
    X_train = pd.DataFrame(
        preprocessor.fit_transform(X_train_init),
        columns=numerical_cols + categorical_cols,
        index=X_train_init.index
    )

    X_test = pd.DataFrame(
        preprocessor.transform(X_test_init),
        columns=numerical_cols + categorical_cols,
        index=X_test_init.index
    )

    # Convert encoded categorical columns back to category dtype
    for col in categorical_cols:
        X_train[col] = X_train[col].astype('int32').astype('category')
        X_test[col] = X_test[col].astype('int32').astype('category')

    # Optionally focus on most important features
    class_important_cols = ['Fare', 'Age', 'FamilySize']
    X_train = X_train[class_important_cols]
    X_test = X_test[class_important_cols]


def coverage_pipeline_basic():
    numerical_cols = ['Elevation', 'Aspect', 'Slope', 'Horizontal_Distance_To_Hydrology', 'Vertical_Distance_To_Hydrology', 'Horizontal_Distance_To_Roadways', 'Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm', 'Horizontal_Distance_To_Fire_Points' ]
    categorical_cols = ['Soil_Type_Ordinal', 'Wilderness_Area_Ordinal']
    target_col = 'Cover_Type'

    df = pd.read_csv('data/covertype_dataset_transformed.csv').sample(frac=0.3, random_state=42)

    encoder = OrdinalEncoder()

    df[categorical_cols + [target_col]] = encoder.fit_transform(df[categorical_cols + [target_col]])
    df[categorical_cols + [target_col]] = df[categorical_cols + [target_col]].astype('int32').astype('category')

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)


def obesity_pipeline_basic():
    categorical_cols = [
    'Gender', 'family_history_with_overweight', 'FAVC', 'FCVC', 'NCP', 'CAEC',
        'SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE', 'CALC', 'MTRANS'
    ]

    numerical_cols = ['Age', 'Height', 'Weight']

    target_col = 'NObeyesdad'

    obesity_df = pd.read_csv('data/obesity_data.csv').drop_duplicates()

    obesity_df[categorical_cols + [target_col]] = obesity_df[categorical_cols + [target_col]].astype('category')

    encoder = OrdinalEncoder()
    obesity_df[categorical_cols] = encoder.fit_transform(obesity_df[categorical_cols])
    obesity_df[categorical_cols] = obesity_df[categorical_cols].astype('int32').astype('category')

    X = obesity_df.drop(columns=[target_col])
    y = obesity_df[target_col]

    X_train_init, X_test_init, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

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
