from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
import pandas as pd
from prince import FAMD
from sklearn.preprocessing import StandardScaler







class DatasetPreprocessor:
    def __init__(self):
        self.csv_path = None
        self.numerical_cols = []
        self.categorical_cols = []
        self.selected_features = []
        self.target_col = None
        self.sample_frac = 1.0

        self.df = None
        self.X_train_init = None
        self.X_test_init = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load_data(self):
        self.df = pd.read_csv(self.csv_path).drop_duplicates()
        self.df = self.df.sample(frac=self.sample_frac, random_state=42)

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Override in subclass"""
        return df

    def update_feature_lists(self):
        self.numerical_cols = [col for col in self.numerical_cols if col in self.selected_features]
        self.categorical_cols = [col for col in self.categorical_cols if col in self.selected_features]

    def categorical_encoding(self):
        encoder = OrdinalEncoder()
        self.df[self.categorical_cols] = encoder.fit_transform(self.df[self.categorical_cols])
        self.df[self.categorical_cols] = self.df[self.categorical_cols].astype('int32').astype('category')

    def dataset_split(self):
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    def preprocess(self):
        self.load_data()
        self.df = self.feature_engineering(self.df)
        self.update_feature_lists()
        self.categorical_encoding()
        self.X_train_init, self.X_test_init, self.y_train, self.y_test = self.dataset_split()
        return self.X_train_init, self.X_test_init, self.y_train, self.y_test


class ScalerTransform:
    def transform(self):
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(self.X_train_init[self.numerical_cols]),
            columns=self.numerical_cols,
            index=self.X_train_init.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(self.X_test_init[self.numerical_cols]),
            columns=self.numerical_cols,
            index=self.X_test_init.index
        )

        self.X_train = pd.concat([X_train_scaled, self.X_train_init[self.categorical_cols]], axis=1)
        self.X_test = pd.concat([X_test_scaled, self.X_test_init[self.categorical_cols]], axis=1)


class FAMDTransform:
    def transform(self, n_components=5):
        famd = FAMD(n_components=n_components, random_state=42)
        self.X_train = famd.fit_transform(self.X_train_init)
        self.X_test = famd.transform(self.X_test_init)



class TitanicPreprocessor(DatasetPreprocessor):
    def __init__(self):
        super().__init__()
        self.csv_path = 'data/titanic_dataset.csv'
        self.numerical_cols = ['Age', 'Fare']
        self.categorical_cols = ['SibSp', 'Parch', 'FamilySize', 'Sex', 'Embarked', 'Pclass', 'Title']
        self.selected_features = []

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:

        df = self.df.copy()

        df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)

        df['FamilySize'] = df['SibSp'] + df['Parch']

        df['Age'] = df['Age'].fillna(df.groupby(['Sex', 'SibSp'], observed=True)['Age'].transform('median'))
        df = df.dropna(subset=['Age', 'Embarked'])

        df['Title'] = df['Title'].map({
            'Capt': 'Mr', 'Col': 'Mr', 'Countess': 'Miss', 'Don': 'Mr', 'Dr': 'Dr',
            'Jonkheer': 'Mr', 'Lady': 'Mrs', 'Major': 'Mr', 'Master': 'Master',
            'Miss': 'Miss', 'Mlle': 'Miss', 'Mme': 'Mrs', 'Mr': 'Mr',
            'Mrs': 'Mrs', 'Ms': 'Miss', 'Rev': 'Mr', 'Sir': 'Mr'
        })
        df.drop(columns=['Cabin', 'Ticket', 'PassengerId', 'Name'], inplace=True)
        return df



class TitanicSurvivalPreprocessor(TitanicPreprocessor):
    def __init__(self):
        super().__init__()
        self.target_col = 'Survived'


class TitanicClassPreprocessor(TitanicPreprocessor):
    def __init__(self):
        super().__init__()
        self.target_col = 'Pclass'
        


class TitanicSurvivalScalerPreprocessor(TitanicSurvivalPreprocessor, ScalerTransform):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Fare', 'Age', 'Sex', 'Title', 'Pclass', 'FamilySize']
    
    
    def process_dataset(self):
        self.preprocess()
        self.transform()
        return self.X_train, self.X_test, self.y_train, self.y_test

class TitanicSurvivalFAMDPreprocessor(TitanicSurvivalPreprocessor, FAMDTransform):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Fare', 'Age', 'Sex', 'Title']
    
    def process_dataset(self):
        self.preprocess()
        self.transform(n_components=6)
        return self.X_train, self.X_test, self.y_train, self.y_test


class TitanicClassScalerPreprocessor(TitanicClassPreprocessor, ScalerTransform):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Fare', 'Age', 'FamilySize', 'SibSp', 'Survived']

    def process_dataset(self):
        self.preprocess()
        self.transform()
        return self.X_train, self.X_test, self.y_train, self.y_test


class TitanicClassFAMDPreprocessor(TitanicClassPreprocessor, FAMDTransform):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Fare', 'Age', 'FamilySize']

    def process_dataset(self):
        self.preprocess()
        self.transform(n_components=9)
        return self.X_train, self.X_test, self.y_train, self.y_test


class ObesityPreprocessor(DatasetPreprocessor):
    def __init__(self):
        super().__init__()
        self.csv_path = 'data/obesity_data.csv'
        self.numerical_cols = ['Age', 'Height', 'Weight']
        self.categorical_cols = ['Gender', 'family_history_with_overweight', 'FAVC', 'FCVC', 'NCP', 'CAEC','SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE', 'CALC', 'MTRANS']
        self.target_col = 'NObeyesdad'


class ObesityScalerPreprocessor(ObesityPreprocessor, ScalerTransform):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Weight', 'Height', 'Age', 'Gender', 'FCVC', 'CALC', 'NCP']
        # self.selected_features = ['Weight', 'Height', 'Age', 'Gender']

    def process_dataset(self):
        self.preprocess()
        self.transform()
        return self.X_train, self.X_test, self.y_train, self.y_test


class ObesityFAMDPreprocessor(ObesityPreprocessor, FAMDTransform):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Weight', 'Height', 'Age', 'Gender']

    def process_dataset(self):
        self.preprocess()
        self.transform(n_components=4)
        return self.X_train, self.X_test, self.y_train, self.y_test


class CoveragePreprocessor(DatasetPreprocessor):
    def __init__(self):
        super().__init__()
        self.csv_path = 'data/covertype_dataset_transformed.csv'
        self.numerical_cols = ['Elevation', 'Aspect', 'Slope', 'Horizontal_Distance_To_Hydrology', 'Vertical_Distance_To_Hydrology', 'Horizontal_Distance_To_Roadways', 'Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm', 'Horizontal_Distance_To_Fire_Points' ]
        self.categorical_cols = ['Soil_Type_Ordinal', 'Wilderness_Area_Ordinal']
        self.target_col = 'Cover_Type'


class CoverageScalerPreprocessor(CoveragePreprocessor, ScalerTransform):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Elevation','Soil_Type_Ordinal','Horizontal_Distance_To_Roadways', 'Horizontal_Distance_To_Fire_Points', 'Hillshade_9am','Horizontal_Distance_To_Hydrology','Wilderness_Area_Ordinal','Aspect','Vertical_Distance_To_Hydrology']

    def process_dataset(self):
        self.preprocess()
        self.transform()
        return self.X_train, self.X_test, self.y_train, self.y_test


class CoverageFAMDPreprocessor(CoveragePreprocessor, FAMDTransform):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Elevation','Soil_Type_Ordinal','Horizontal_Distance_To_Roadways', 'Horizontal_Distance_To_Fire_Points', 'Hillshade_9am','Horizontal_Distance_To_Hydrology','Wilderness_Area_Ordinal','Aspect','Vertical_Distance_To_Hydrology']

    def process_dataset(self):
        self.preprocess()
        self.transform(n_components=45)
        return self.X_train, self.X_test, self.y_train, self.y_test
    




