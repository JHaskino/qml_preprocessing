from .preprocessing_baseclasses import DatasetPreprocessor, ScalerTransform, FAMDTransform, MinMaxScaler
from .aes.autoencoder_baseclasses import BaseAutoencoder
from .aes.categorical_embedding import CategoricalEmbedder, one_hot




class TitanicPreprocessor(DatasetPreprocessor):
    def __init__(self):
        super().__init__()
        self.csv_path = 'data/titanic_dataset.csv'
        self.numerical_cols = ['Age', 'Fare']
        self.categorical_cols = ['SibSp', 'Parch', 'FamilySize', 'Sex', 'Embarked', 'Pclass', 'Title']

    def feature_engineering(self, df):

        df = df.copy()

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


class TitanicSurvivalScalerPreprocessor(TitanicSurvivalPreprocessor, ScalerTransform):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Fare', 'Age', 'Sex', 'Title', 'Pclass', 'FamilySize']
        self.preprocess()
        self.transform()
    
    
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
        self.transform(n_components=7)
        return self.X_train, self.X_test, self.y_train, self.y_test


class TitanicSurvivalMinMaxPreprocessor(TitanicSurvivalPreprocessor, MinMaxScaler):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Fare', 'Age', 'Sex', 'Title', 'Pclass', 'FamilySize']
        self.preprocess()
        self.transform()
    
    
    def process_dataset(self):
        self.preprocess()
        self.transform()
        return self.X_train, self.X_test, self.y_train, self.y_test


class TitanicSurvivalOneHotAutoencoder(TitanicSurvivalScalerPreprocessor, BaseAutoencoder):
    def __init__(self):
        # Initialize nn.Module first
        BaseAutoencoder.__init__(self)
        # Then initialize the preprocessor
        TitanicSurvivalScalerPreprocessor.__init__(self)

        self.encoding_dim = 1
        self.hidden_dims = None  # one-layer AE
        self.epochs = 500
        self.learning_rate = 0.001
        self.batch_size = 32

    def run_encoding(self):
        X_train_cat_oh, X_test_cat_oh = self.one_hot(self.X_train[self.categorical_cols], self.X_test[self.categorical_cols])
        self.input_dim = X_train_cat_oh.shape[1]

        trained_model = self.run_encoder(X_train_cat_oh, X_test_cat_oh)
        X_train_encoded_cat = self.encode_categorical_features(X_train_cat_oh, trained_model, embedding=False)
        X_test_encoded_cat = self.encode_categorical_features(X_test_cat_oh, trained_model, embedding=False)

        self.X_train = self.combine_features(X_train_encoded_cat, self.X_train[self.numerical_cols])
        self.X_test = self.combine_features(X_test_encoded_cat, self.X_test[self.numerical_cols])

        return self.X_train, self.X_test, self.y_train, self.y_test



class TitanicClassPreprocessor(TitanicPreprocessor):
    def __init__(self):
        super().__init__()
        self.target_col = 'Pclass'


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
        self.sample_frac = 0.25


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
        self.transform(n_components=47)
        return self.X_train, self.X_test, self.y_train, self.y_test
    








__all__ = [
    'TitanicSurvivalScalerPreprocessor',
    'TitanicSurvivalFAMDPreprocessor',
    'TitanicClassScalerPreprocessor',
    'TitanicClassFAMDPreprocessor',
    'ObesityScalerPreprocessor',
    'ObesityFAMDPreprocessor',
    'CoverageScalerPreprocessor',
    'CoverageFAMDPreprocessor'
]