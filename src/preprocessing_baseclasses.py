from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
import pandas as pd


class DatasetPreprocessor:
    def __init__(self):
        self.csv_path = None
        self.numerical_cols = []
        self.categorical_cols = []
        self.selected_features = []
        self.target_col = None
        self.sample_frac = 1.0
        self.post_frac = 1.0

        self.df = None
        self.X_train_init = None
        self.X_test_init  = None
        self.X_train      = None
        self.X_test       = None
        self.y_train      = None
        self.y_test       = None

    def load_data(self):
        df = pd.read_csv(self.csv_path).drop_duplicates()
        df = df.sample(frac=self.sample_frac, random_state=42)
        return df

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def update_feature_lists(self, df):
        self.numerical_cols   = [col for col in self.numerical_cols   if col in self.selected_features]
        self.categorical_cols = [col for col in self.categorical_cols if col in self.selected_features]
        return df[self.selected_features + [self.target_col]]

    def categorical_encoding(self, df):
        enc = OrdinalEncoder()
        df[self.categorical_cols] = enc.fit_transform(df[self.categorical_cols])
        df[self.categorical_cols] = df[self.categorical_cols].astype('int32').astype('category')
        return df

    def dataset_split(self, df):
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]
        X_train, X_test, y_train_init, y_test_init = train_test_split(
            X, y, test_size=0.2, random_state=35, stratify=y
        )
        self.y_train = y_train_init.reset_index(drop=True).to_numpy()
        self.y_test  = y_test_init.reset_index(drop=True).to_numpy()
        return X_train.reset_index(drop=True), X_test.reset_index(drop=True)

    def preprocess(self):
        df = self.load_data()
        df = self.feature_engineering(df)
        df = self.update_feature_lists(df)
        df = self.categorical_encoding(df)
        df = df.sample(frac=self.post_frac, random_state=42)
        self.X_train_init, self.X_test_init = self.dataset_split(df)



__all__ = [
    'DatasetPreprocessor'
    ]