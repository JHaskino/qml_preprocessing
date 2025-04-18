import pandas as pd

from src.dataset_subclasses import TitanicSurvivalScalerPreprocessor, ObesityScalerPreprocessor, TitanicClassScalerPreprocessor, CoverageScalerPreprocessor
from src.transform_utils import MinMaxScaleTransform, StandardScaleTransform, OneHotTransform, FAMDTransform
from src.aes.categorical_embedding import CategoricalEmbedder
from src.aes.autoencoder_baseclasses import BaseAutoencoder




class TitanicSurvival_EmbeddedAE_Scaled(TitanicSurvivalScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.emb_epochs     = None
        self.emb_lr         = None
        self.emb_bs         = None
        self.ae_epochs  = ae_epochs
        self.ae_dim      = ae_dim
        self.cat_ae_bs      = None
        self.num_ae_dim     = None
        self.num_ae_epochs  = None
        self.num_ae_lr      = None
        self.num_ae_bs      = None

        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) Embed categoricals
        emb_step = CategoricalEmbedder(self.X_train_init[self.categorical_cols])
        X_train_cat_emb, X_test_cat_emb = emb_step.run_embedder(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols],
            epochs=300, 
            batch_size=32
        )

        # 3) AE the cat embeddings down to 1 column
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_cat_emb, X_test_cat_emb, embedding=True)

        # 5) Concatenate - Fix: Use X_test_init for test set numerical columns
        X_train_comb = pd.concat([
            X_train_cat_ae, 
            self.X_train_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)
        X_test_comb = pd.concat([
            X_test_cat_ae, 
            self.X_test_init[self.numerical_cols].reset_index(drop=True)  # Changed from X_train_init to X_test_init
        ], axis=1)

        # 6) Min‑Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(
            X_train_comb, 
            X_test_comb, 
            numerical_cols=X_train_comb.columns, 
            categorical_cols=[]
        )

        # 7) return final splits
        return X_train_scaled, X_test_scaled, self.y_train, self.y_test


class TitanicSurvival_OneHotAE_Scaled(TitanicSurvivalScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.ae_epochs = ae_epochs
        self.ae_dim = ae_dim
        
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) One-hot encode categoricals
        one_hot = OneHotTransform()
        X_train_oh, X_test_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )

        # 3) AE the one-hot encodings down
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_oh, X_test_oh, embedding=True)

        # 4) Concatenate
        X_train_comb = pd.concat([
            X_train_cat_ae,
            self.X_train_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)
        X_test_comb = pd.concat([
            X_test_cat_ae,
            self.X_test_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)

        # 5) Min-Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(
            X_train_comb,
            X_test_comb,
            numerical_cols=X_train_comb.columns,
            categorical_cols=[]
        )

        return X_train_scaled, X_test_scaled, self.y_train, self.y_test



class TitanicClass_EmbeddedAE_Scaled(TitanicClassScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.emb_epochs     = None
        self.emb_lr         = None
        self.emb_bs         = None
        self.ae_epochs  = ae_epochs
        self.ae_dim      = ae_dim
        self.cat_ae_bs      = None
        self.num_ae_dim     = None
        self.num_ae_epochs  = None
        self.num_ae_lr      = None
        self.num_ae_bs      = None

        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) Embed categoricals
        emb_step = CategoricalEmbedder(self.X_train_init[self.categorical_cols])
        X_train_cat_emb, X_test_cat_emb = emb_step.run_embedder(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols],
            epochs=300, 
            batch_size=32
        )

        # 3) AE the cat embeddings down to 1 column
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_cat_emb, X_test_cat_emb, embedding=True)

        # 5) Concatenate - Fix: Use X_test_init for test set numerical columns
        X_train_comb = pd.concat([
            X_train_cat_ae, 
            self.X_train_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)
        X_test_comb = pd.concat([
            X_test_cat_ae, 
            self.X_test_init[self.numerical_cols].reset_index(drop=True)  # Changed from X_train_init to X_test_init
        ], axis=1)

        # 6) Min‑Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(
            X_train_comb, 
            X_test_comb, 
            numerical_cols=X_train_comb.columns, 
            categorical_cols=[]
        )

        # 7) return final splits
        return X_train_scaled, X_test_scaled, self.y_train, self.y_test


class TitanicClass_OneHotAE_Scaled(TitanicClassScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.ae_epochs = ae_epochs
        self.ae_dim = ae_dim
        
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) One-hot encode categoricals
        one_hot = OneHotTransform()
        X_train_oh, X_test_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )

        # 3) AE the one-hot encodings down
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_oh, X_test_oh, embedding=True)

        # 4) Concatenate
        X_train_comb = pd.concat([
            X_train_cat_ae,
            self.X_train_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)
        X_test_comb = pd.concat([
            X_test_cat_ae,
            self.X_test_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)

        # 5) Min-Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(
            X_train_comb,
            X_test_comb,
            numerical_cols=X_train_comb.columns,
            categorical_cols=[]
        )

        return X_train_scaled, X_test_scaled, self.y_train, self.y_test


class Obesity_EmbeddedAE_Scaled(ObesityScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.emb_epochs     = None
        self.emb_lr         = None
        self.ae_epochs  = ae_epochs
        self.ae_dim      = ae_dim
        self.cat_ae_bs      = None
        self.num_ae_dim     = None
        self.num_ae_epochs  = None
        self.num_ae_lr      = None
        self.num_ae_bs      = None

        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) Embed categoricals
        emb_step = CategoricalEmbedder(self.X_train_init[self.categorical_cols])
        X_train_cat_emb, X_test_cat_emb = emb_step.run_embedder(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols],
            epochs=300, 
            batch_size=32
        )

        # 3) AE the cat embeddings down to 1 column
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_cat_emb, X_test_cat_emb, embedding=True)

        # 5) Concatenate - Fix: Use X_test_init for test set numerical columns
        X_train_comb = pd.concat([
            X_train_cat_ae, 
            self.X_train_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)
        X_test_comb = pd.concat([
            X_test_cat_ae, 
            self.X_test_init[self.numerical_cols].reset_index(drop=True)  # Changed from X_train_init to X_test_init
        ], axis=1)

        # 6) Min‑Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(
            X_train_comb, 
            X_test_comb, 
            numerical_cols=X_train_comb.columns, 
            categorical_cols=[]
        )

        # 7) return final splits
        return X_train_scaled, X_test_scaled, self.y_train, self.y_test


class Obesity_OneHotAE_Scaled(ObesityScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.ae_epochs = ae_epochs
        self.ae_dim = ae_dim
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) One-hot encode categoricals
        one_hot = OneHotTransform()
        X_train_oh, X_test_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )

        # 3) AE the one-hot encodings down
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_oh, X_test_oh, embedding=True)

        # 4) Concatenate
        X_train_comb = pd.concat([
            X_train_cat_ae,
            self.X_train_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)
        X_test_comb = pd.concat([
            X_test_cat_ae,
            self.X_test_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)

        # 5) Min-Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(
            X_train_comb,
            X_test_comb,
            numerical_cols=X_train_comb.columns,
            categorical_cols=[]
        )

        return X_train_scaled, X_test_scaled, self.y_train, self.y_test


class Coverage_EmbeddedAE_Scaled(CoverageScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.emb_epochs     = None
        self.emb_lr         = None
        self.ae_epochs  = ae_epochs
        self.ae_dim      = ae_dim
        self.cat_ae_bs      = None
        self.num_ae_dim     = None
        self.num_ae_epochs  = None
        self.num_ae_lr      = None
        self.num_ae_bs      = None

        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) Embed categoricals
        emb_step = CategoricalEmbedder(self.X_train_init[self.categorical_cols])
        X_train_cat_emb, X_test_cat_emb = emb_step.run_embedder(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols],
            epochs=300, 
            batch_size=32
        )

        # 3) AE the cat embeddings down to 1 column
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_cat_emb, X_test_cat_emb, embedding=True)

        # 5) Concatenate - Fix: Use X_test_init for test set numerical columns
        X_train_comb = pd.concat([
            X_train_cat_ae, 
            self.X_train_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)
        X_test_comb = pd.concat([
            X_test_cat_ae, 
            self.X_test_init[self.numerical_cols].reset_index(drop=True)  # Changed from X_train_init to X_test_init
        ], axis=1)

        # 6) Min‑Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(
            X_train_comb, 
            X_test_comb, 
            numerical_cols=X_train_comb.columns, 
            categorical_cols=[]
        )

        # 7) return final splits
        return X_train_scaled, X_test_scaled, self.y_train, self.y_test


class Coverage_OneHotAE_Scaled(CoverageScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.ae_epochs = ae_epochs
        self.ae_dim = ae_dim
        
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) One-hot encode categoricals
        one_hot = OneHotTransform()
        X_train_oh, X_test_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )
        print(X_train_oh.shape)

        # 3) AE the one-hot encodings down
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_oh, X_test_oh, embedding=True)

        # 4) Concatenate
        X_train_comb = pd.concat([
            X_train_cat_ae,
            self.X_train_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)
        X_test_comb = pd.concat([
            X_test_cat_ae,
            self.X_test_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)

        # 5) Min-Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(
            X_train_comb,
            X_test_comb,
            numerical_cols=X_train_comb.columns,
            categorical_cols=[]
        )

        return X_train_scaled, X_test_scaled, self.y_train, self.y_test




__all__ = [
    "TitanicSurvival_EmbeddedAE_Scaled",
    "TitanicSurvival_OneHotAE_Scaled",
    "TitanicClass_EmbeddedAE_Scaled",
    "TitanicClass_OneHotAE_Scaled",
    "Obesity_EmbeddedAE_Scaled",
    "Obesity_OneHotAE_Scaled",
    "Coverage_EmbeddedAE_Scaled",
    "Coverage_OneHotAE_Scaled"
]
