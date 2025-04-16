from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, MinMaxScaler
import pandas as pd
from prince import FAMD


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
        self.df = self.df[self.selected_features + [self.target_col]]

    def categorical_encoding(self):
        encoder = OrdinalEncoder()
        self.df[self.categorical_cols] = encoder.fit_transform(self.df[self.categorical_cols])
        self.df[self.categorical_cols] = self.df[self.categorical_cols].astype('int32').astype('category')

    def dataset_split(self):
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        self.X_train_init, self.X_test_init, y_train_init, y_test_init = train_test_split(X, y, test_size=0.2, random_state=35, stratify=y)
        self.y_train = pd.Series(y_train_init).reset_index(drop=True).to_numpy()
        self.y_test = pd.Series(y_test_init).reset_index(drop=True).to_numpy()

    def preprocess(self):
        self.load_data()
        self.df = self.feature_engineering(self.df)
        print(self.df.shape)
        self.update_feature_lists()
        self.categorical_encoding()
        self.dataset_split()

    
    def one_hot(self,X_train, X_test):
        # One-hot encode the categorical features
        from sklearn.preprocessing import OneHotEncoder
        oh_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        return oh_encoder.fit_transform(X_train), oh_encoder.transform(X_test)




class ScalerTransform:
    def transform(self):
    # def transform(self: DatasetPreprocessor):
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

class MinMaxTransform:
    def transform(self):
    # def transform(self: DatasetPreprocessor):
        scaler = MinMaxScaler()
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
    # def transform(self: DatasetPreprocessor, n_components=5):
        famd = FAMD(n_components=n_components, random_state=42)
        self.X_train = famd.fit_transform(self.X_train_init)
        self.X_test = famd.transform(self.X_test_init)