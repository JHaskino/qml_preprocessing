from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
import pandas as pd
from prince import FAMD



class StandardScaleTransform:
    def transform(self, X_train_init, X_test_init, numerical_cols, categorical_cols):
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train_init[numerical_cols]),
            columns=numerical_cols,
            index=X_train_init.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test_init[numerical_cols]),
            columns=numerical_cols,
            index=X_test_init.index
        )
        if len(categorical_cols) > 0:
            return pd.concat([X_train_scaled, X_train_init[categorical_cols]], axis=1), pd.concat([X_test_scaled, X_test_init[categorical_cols]], axis=1)
        return X_train_scaled, X_test_scaled
    
    
class MinMaxScaleTransform:
    def transform(self, X_train_init, X_test_init, numerical_cols, categorical_cols):
        scaler = MinMaxScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train_init[numerical_cols]),
            columns=numerical_cols,
            index=X_train_init.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test_init[numerical_cols]),
            columns=numerical_cols,
            index=X_test_init.index
        )
        if len(categorical_cols) > 0:
            return pd.concat([X_train_scaled, X_train_init[categorical_cols]], axis=1), pd.concat([X_test_scaled, X_test_init[categorical_cols]], axis=1)
        return X_train_scaled, X_test_scaled

class OneHotTransform:
    def transform(self, X_train_cat, X_test_cat):
        oh_encoder = OneHotEncoder(sparse_output=False)
        X_train_oh = pd.DataFrame(oh_encoder.fit_transform(X_train_cat))
        X_test_oh = pd.DataFrame(oh_encoder.transform(X_test_cat))
        return X_train_oh, X_test_oh

class FAMDTransform:
    def transform(self, X_train, X_test, n_components=5):
    # def transform(self: DatasetPreprocessor, n_components=5):
        famd = FAMD(n_components=n_components, random_state=42)
        X_train_famd = famd.fit_transform(X_train)
        X_test_famd = famd.transform(X_test)
        return X_train_famd.reset_index(drop=True), X_test_famd.reset_index(drop=True)
    