import pandas as pd
from sklearn.decomposition import PCA

from src.dataset_subclasses import TitanicSurvivalScalerPreprocessor, ObesityScalerPreprocessor, TitanicClassScalerPreprocessor, CoverageScalerPreprocessor
from src.transform_utils import MinMaxScaleTransform, StandardScaleTransform, OneHotTransform, FAMDTransform
from src.aes.categorical_embedding import CategoricalEmbedder
from src.aes.autoencoder_baseclasses import BaseAutoencoder, BaseNumericalAutoencoder






class TitanicSurvival_OneHotAE_Scaled(TitanicSurvivalScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.ae_epochs = ae_epochs
        self.ae_dim = ae_dim
        self.dataset_name = type(self).__name__
        
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # One-hot encode categoricals
        one_hot = OneHotTransform()
        X_train_oh, X_test_oh = one_hot.transform(self.X_train_init[self.categorical_cols], self.X_test_init[self.categorical_cols])

        # AE the one-hot encodings down - pass dataset name
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_oh, X_test_oh, embedding=True, dataset_name=self.dataset_name)

        # 4) Concatenate
        X_train_comb = pd.concat([X_train_cat_ae, self.X_train_init[self.numerical_cols].reset_index(drop=True)], axis=1)
        X_test_comb = pd.concat([X_test_cat_ae, self.X_test_init[self.numerical_cols].reset_index(drop=True)], axis=1)

        # 5) Min-Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(X_train_comb, X_test_comb, numerical_cols=X_train_comb.columns, categorical_cols=[])


        return X_train_scaled, X_test_scaled, self.y_train, self.y_test



class TitanicClass_OneHotAE_Scaled(TitanicClassScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.ae_epochs = ae_epochs
        self.ae_dim = ae_dim
        self.dataset_name = type(self).__name__
        
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # One-hot encode categoricals
        one_hot = OneHotTransform()
        X_train_oh, X_test_oh = one_hot.transform(self.X_train_init[self.categorical_cols], self.X_test_init[self.categorical_cols])

        # AE the one-hot encodings down - pass dataset name
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_oh, X_test_oh, embedding=True, dataset_name=self.dataset_name)

        # 4) Concatenate
        X_train_comb = pd.concat([X_train_cat_ae, self.X_train_init[self.numerical_cols].reset_index(drop=True)], axis=1)
        X_test_comb = pd.concat([X_test_cat_ae, self.X_test_init[self.numerical_cols].reset_index(drop=True)], axis=1)

        # 5) Min-Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(X_train_comb, X_test_comb, numerical_cols=X_train_comb.columns, categorical_cols=[])


        return X_train_scaled, X_test_scaled, self.y_train, self.y_test




class Obesity_OneHotAE_Scaled(ObesityScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.ae_epochs = ae_epochs
        self.ae_dim = ae_dim
        self.dataset_name = type(self).__name__
        
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # One-hot encode categoricals
        one_hot = OneHotTransform()
        X_train_oh, X_test_oh = one_hot.transform(self.X_train_init[self.categorical_cols], self.X_test_init[self.categorical_cols])

        # AE the one-hot encodings down - pass dataset name
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_oh, X_test_oh, embedding=True, dataset_name=self.dataset_name)

        # 4) Concatenate
        X_train_comb = pd.concat([X_train_cat_ae, self.X_train_init[self.numerical_cols].reset_index(drop=True)], axis=1)
        X_test_comb = pd.concat([X_test_cat_ae, self.X_test_init[self.numerical_cols].reset_index(drop=True)], axis=1)

        # 5) Min-Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(X_train_comb, X_test_comb, numerical_cols=X_train_comb.columns, categorical_cols=[])

        return X_train_scaled, X_test_scaled, self.y_train, self.y_test




class Coverage_OneHotAE_Scaled(CoverageScalerPreprocessor):
    def __init__(self, ae_epochs=500, ae_dim=2):
        super().__init__()
        # AE hyperparams
        self.ae_epochs = ae_epochs
        self.ae_dim = ae_dim
        self.dataset_name = type(self).__name__
        
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # One-hot encode categoricals
        one_hot = OneHotTransform()
        X_train_oh, X_test_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )

        # AE the one-hot encodings down - pass dataset name
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_oh, X_test_oh, embedding=True, dataset_name=self.dataset_name)

        # 4) Concatenate
        X_train_comb = pd.concat([X_train_cat_ae, self.X_train_init[self.numerical_cols].reset_index(drop=True)], axis=1)
        X_test_comb = pd.concat([X_test_cat_ae, self.X_test_init[self.numerical_cols].reset_index(drop=True)], axis=1)

        # 5) Min-Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(X_train_comb, X_test_comb, numerical_cols=X_train_comb.columns, categorical_cols=[])

        return X_train_scaled, X_test_scaled, self.y_train, self.y_test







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
        self.dataset_name = type(self).__name__
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        
        # 2) Embed categoricals
        emb_step = CategoricalEmbedder(self.X_train_init[self.categorical_cols])
        X_train_cat_emb, X_test_cat_emb = emb_step.run_embedder(self.X_train_init[self.categorical_cols], self.X_test_init[self.categorical_cols], epochs=300, batch_size=32, dataset_name=self.dataset_name)

        # 3) AE the cat embeddings down to 1 column
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_train_cat_emb, X_test_cat_emb, embedding=True, dataset_name=self.dataset_name)

        # 5) Concatenate - Fix: Use X_test_init for test set numerical columns
        X_train_comb = pd.concat([X_train_cat_ae, self.X_train_init[self.numerical_cols].reset_index(drop=True)], axis=1)
        X_test_comb = pd.concat([X_test_cat_ae, self.X_test_init[self.numerical_cols].reset_index(drop=True)], axis=1)

        # 6) Min‑Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(X_train_comb, X_test_comb, numerical_cols=X_train_comb.columns, categorical_cols=[])

        # 7) return final splits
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
        self.dataset_name = type(self).__name__
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) Embed categoricals
        emb_step = CategoricalEmbedder(self.X_train_init[self.categorical_cols])
        X_train_cat_emb, X_test_cat_emb = emb_step.run_embedder(
            self.X_train_init[self.categorical_cols], 
            self.X_test_init[self.categorical_cols], 
            epochs=300, 
            batch_size=32,
            dataset_name=self.dataset_name
        )

        # 3) AE the cat embeddings down to 1 column
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(
            X_train_cat_emb, 
            X_test_cat_emb, 
            embedding=True,
            dataset_name=self.dataset_name
        )

        # 5) Concatenate
        X_train_comb = pd.concat([X_train_cat_ae, self.X_train_init[self.numerical_cols].reset_index(drop=True)], axis=1)
        X_test_comb = pd.concat([X_test_cat_ae, self.X_test_init[self.numerical_cols].reset_index(drop=True)], axis=1)

        # 6) Min‑Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(X_train_comb, X_test_comb, numerical_cols=X_train_comb.columns, categorical_cols=[])

        # 7) return final splits
        return X_train_scaled, X_test_scaled, self.y_train, self.y_test

class Obesity_EmbeddedAE_Scaled(ObesityScalerPreprocessor):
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
        self.dataset_name = type(self).__name__
        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) Embed categoricals
        emb_step = CategoricalEmbedder(self.X_train_init[self.categorical_cols])
        X_train_cat_emb, X_test_cat_emb = emb_step.run_embedder(
            self.X_train_init[self.categorical_cols], 
            self.X_test_init[self.categorical_cols], 
            epochs=300, 
            batch_size=32,
            dataset_name=self.dataset_name
        )

        # 3) AE the cat embeddings down to 1 column
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(
            X_train_cat_emb, 
            X_test_cat_emb, 
            embedding=True,
            dataset_name=self.dataset_name
        )

        # 5) Concatenate
        X_train_comb = pd.concat([X_train_cat_ae, self.X_train_init[self.numerical_cols].reset_index(drop=True)], axis=1)
        X_test_comb = pd.concat([X_test_cat_ae, self.X_test_init[self.numerical_cols].reset_index(drop=True)], axis=1)

        # 6) Min‑Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(X_train_comb, X_test_comb, numerical_cols=X_train_comb.columns, categorical_cols=[])

        # 7) return final splits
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
        self.dataset_name = type(self).__name__

        # 1) run the base preprocessing
        self.preprocess()

    def run_steps(self):
        # 2) Embed categoricals
        emb_step = CategoricalEmbedder(self.X_train_init[self.categorical_cols])
        X_train_cat_emb, X_test_cat_emb = emb_step.run_embedder(
            self.X_train_init[self.categorical_cols], 
            self.X_test_init[self.categorical_cols], 
            epochs=300, 
            batch_size=32,
            dataset_name=self.dataset_name
        )

        # 3) AE the cat embeddings down to 1 column
        cat_ae = BaseAutoencoder(encoding_dim=self.ae_dim, hidden_dims=None, lr=0.001, epochs=self.ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(
            X_train_cat_emb, 
            X_test_cat_emb, 
            embedding=True,
            dataset_name=self.dataset_name
        )

        # 5) Concatenate
        X_train_comb = pd.concat([X_train_cat_ae, self.X_train_init[self.numerical_cols].reset_index(drop=True)], axis=1)
        X_test_comb = pd.concat([X_test_cat_ae, self.X_test_init[self.numerical_cols].reset_index(drop=True)], axis=1)

        # 6) Min‑Max scale
        scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = scaler.transform(X_train_comb, X_test_comb, numerical_cols=X_train_comb.columns, categorical_cols=[])

        # 7) return final splits
        return X_train_scaled, X_test_scaled, self.y_train, self.y_test


"""
Numerical AEs
"""


class TitanicSurvival_OneHotCatAE_NumAE(TitanicSurvivalScalerPreprocessor):
    def __init__(self, cat_ae_dim=2, num_ae_dim=2, ae_epochs=500):
        super().__init__()
        self.cat_ae_dim = cat_ae_dim
        self.num_ae_dim = num_ae_dim
        self.ae_epochs  = ae_epochs
        self.dataset_name = type(self).__name__
        self.preprocess()

    def run_steps(self):
        # 1) One‑hot encode your categorical columns
        one_hot = OneHotTransform()
        X_tr_oh, X_te_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )

        # 2) AE down the one‑hots *as an embedding*
        cat_ae = BaseAutoencoder(
            encoding_dim=self.cat_ae_dim,
            hidden_dims=None,
            lr=1e-3,
            epochs=self.ae_epochs,
            batch_size=32
        )
        # ← embedding=True here!
        X_tr_cat_enc, X_te_cat_enc = cat_ae.run(
            X_tr_oh, X_te_oh,
            embedding=True,
            dataset_name=self.dataset_name
        )
        # give them real column names
        cat_cols = [f"cat_ae_{i}" for i in range(self.cat_ae_dim)]
        X_tr_cat_ae = pd.DataFrame(X_tr_cat_enc, columns=cat_cols)
        X_te_cat_ae = pd.DataFrame(X_te_cat_enc, columns=cat_cols)

        # 3) **Scale** the raw numericals *before* AE
        num_scaler = StandardScaleTransform()
        X_tr_num_s, X_te_num_s = num_scaler.transform(
            self.X_train_init[self.numerical_cols],
            self.X_test_init[self.numerical_cols],
            numerical_cols=self.numerical_cols,
            categorical_cols=[]
        )

        # 4) AE down the scaled numericals
        num_ae = BaseAutoencoder(
            encoding_dim=self.num_ae_dim,
            hidden_dims=None,
            lr=1e-3,
            epochs=self.ae_epochs,
            batch_size=32
        )
        # ← embedding=True again
        X_tr_num_enc, X_te_num_enc = num_ae.run(
            X_tr_num_s, X_te_num_s,
            embedding=True,
            dataset_name=self.dataset_name
        )
        num_cols = [f"num_ae_{i}" for i in range(self.num_ae_dim)]
        X_tr_num_ae = pd.DataFrame(X_tr_num_enc, columns=num_cols)
        X_te_num_ae = pd.DataFrame(X_te_num_enc, columns=num_cols)

        # 5) Concatenate your two learned embeddings
        X_train_comb = pd.concat([X_tr_cat_ae, X_tr_num_ae], axis=1)
        X_test_comb  = pd.concat([X_te_cat_ae, X_te_num_ae], axis=1)

        # 6) Final Min–Max to [0,1]
        final_scaler = MinMaxScaleTransform()
        X_train_scaled, X_test_scaled = final_scaler.transform(
            X_train_comb,
            X_test_comb,
            numerical_cols=X_train_comb.columns,
            categorical_cols=[]
        )
        return X_train_scaled, X_test_scaled, self.y_train, self.y_test


class TitanicSurvival_NumericAE_OneHotAE_Scaled(TitanicSurvivalScalerPreprocessor):
    def __init__(self,
                cat_ae_epochs: int = 500,
                cat_ae_dim: int = 2,
                num_ae_epochs: int = 500,
                num_ae_dim: int = 2,
                num_scale: str | None = None):
        super().__init__()
        self.cat_ae_epochs = cat_ae_epochs
        self.cat_ae_dim    = cat_ae_dim
        self.num_ae_epochs = num_ae_epochs
        self.num_ae_dim    = num_ae_dim
        self.num_scale     = num_scale
        self.dataset_name = type(self).__name__
        self.preprocess()

    def run_steps(self):
        # 1) One‑hot encode categoricals
        one_hot = OneHotTransform()
        X_tr_cat_oh, X_te_cat_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )

        cat_ae = BaseAutoencoder(encoding_dim=self.cat_ae_dim, hidden_dims=None, lr=0.001, epochs=self.cat_ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_tr_cat_oh, X_te_cat_oh, embedding=True)
        # build numeric AE, passing through pre‑scaled data unchanged
        num_ae = BaseNumericalAutoencoder(
            encoding_dim=self.num_ae_dim,
            hidden_dims=None,
            lr=0.001,
            epochs=self.num_ae_epochs,
            batch_size=32,
            scale=self.num_scale
        )
        X_tr_num_ae, X_te_num_ae = num_ae.run(
            self.X_train_init[self.numerical_cols],
            self.X_test_init[self.numerical_cols]
        )
        # 4) Concatenate cat-AE + num-AE embeddings
        X_tr_comb = pd.concat([
            X_train_cat_ae.reset_index(drop=True),
            X_tr_num_ae.reset_index(drop=True)
        ], axis=1)
        X_te_comb = pd.concat([
            X_test_cat_ae.reset_index(drop=True),
            X_te_num_ae.reset_index(drop=True)
        ], axis=1)
        # # 5) Final Min-Max scaling over the full feature set
        # X_tr_comb.columns = X_tr_comb.columns.astype(str)
        # X_te_comb.columns = X_te_comb.columns.astype(str)
        # all_cols = X_tr_comb.columns.tolist()          # now length 8
        # scaler = MinMaxScaleTransform()
        # X_tr_final, X_te_final = scaler.transform(
        #     X_tr_comb, X_te_comb,
        #     numerical_cols=all_cols,
        #     categorical_cols=[]
        # )
        return X_tr_comb, X_te_comb, self.y_train, self.y_test



class Obesity_NumericAE_OneHotAE_Scaled(ObesityScalerPreprocessor):
    def __init__(self,
                cat_ae_epochs: int = 500,
                cat_ae_dim: int = 2,
                num_ae_epochs: int = 500,
                num_ae_dim: int = 2,
                num_scale: str | None = None):
        super().__init__()
        self.cat_ae_epochs = cat_ae_epochs
        self.cat_ae_dim    = cat_ae_dim
        self.num_ae_epochs = num_ae_epochs
        self.num_ae_dim    = num_ae_dim
        self.num_scale     = num_scale
        self.dataset_name = type(self).__name__
        self.preprocess()

    def run_steps(self):
        # 1) One‑hot encode categoricals
        one_hot = OneHotTransform()
        X_tr_cat_oh, X_te_cat_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )

        cat_ae = BaseAutoencoder(encoding_dim=self.cat_ae_dim, hidden_dims=None, lr=0.001, epochs=self.cat_ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_tr_cat_oh, X_te_cat_oh, embedding=True)
        # build numeric AE, passing through pre‑scaled data unchanged
        num_ae = BaseNumericalAutoencoder(
            encoding_dim=self.num_ae_dim,
            hidden_dims=None,
            lr=0.001,
            epochs=self.num_ae_epochs,
            batch_size=32,
            scale=self.num_scale
        )
        X_tr_num_ae, X_te_num_ae = num_ae.run(
            self.X_train_init[self.numerical_cols],
            self.X_test_init[self.numerical_cols]
        )
        # 4) Concatenate cat-AE + num-AE embeddings
        X_tr_comb = pd.concat([
            X_train_cat_ae.reset_index(drop=True),
            X_tr_num_ae.reset_index(drop=True)
        ], axis=1)
        X_te_comb = pd.concat([
            X_test_cat_ae.reset_index(drop=True),
            X_te_num_ae.reset_index(drop=True)
        ], axis=1)
        # # 5) Final Min-Max scaling over the full feature set
        # X_tr_comb.columns = X_tr_comb.columns.astype(str)
        # X_te_comb.columns = X_te_comb.columns.astype(str)
        # all_cols = X_tr_comb.columns.tolist()          # now length 8
        # scaler = MinMaxScaleTransform()
        # X_tr_final, X_te_final = scaler.transform(
        #     X_tr_comb, X_te_comb,
        #     numerical_cols=all_cols,
        #     categorical_cols=[]
        # )
        return X_tr_comb, X_te_comb, self.y_train, self.y_test


class Coverage_NumericAE_OneHotAE_Scaled(CoverageScalerPreprocessor):
    def __init__(self,
                cat_ae_epochs: int = 500,
                cat_ae_dim: int = 1,
                num_ae_epochs: int = 500,
                num_ae_dim: int = 2,
                num_scale: str | None = None):
        super().__init__()
        self.cat_ae_epochs = cat_ae_epochs
        self.cat_ae_dim    = cat_ae_dim
        self.num_ae_epochs = num_ae_epochs
        self.num_ae_dim    = num_ae_dim
        self.num_scale     = num_scale
        self.dataset_name = type(self).__name__
        self.preprocess()

    def run_steps(self):
        # 1) One‑hot encode categoricals
        one_hot = OneHotTransform()
        X_tr_cat_oh, X_te_cat_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )

        cat_ae = BaseAutoencoder(encoding_dim=self.cat_ae_dim, hidden_dims=None, lr=0.001, epochs=self.cat_ae_epochs, batch_size=32)
        X_train_cat_ae, X_test_cat_ae = cat_ae.run(X_tr_cat_oh, X_te_cat_oh, embedding=True)
        # build numeric AE, passing through pre‑scaled data unchanged
        num_ae = BaseNumericalAutoencoder(
            encoding_dim=self.num_ae_dim,
            hidden_dims=(64,32),
            lr=0.001,
            epochs=self.num_ae_epochs,
            batch_size=32,
            scale=self.num_scale
        )
        X_tr_num_ae, X_te_num_ae = num_ae.run(
            self.X_train_init[self.numerical_cols],
            self.X_test_init[self.numerical_cols]
        )
        # 4) Concatenate cat-AE + num-AE embeddings
        X_tr_comb = pd.concat([
            X_train_cat_ae.reset_index(drop=True),
            X_tr_num_ae.reset_index(drop=True)
        ], axis=1)
        X_te_comb = pd.concat([
            X_test_cat_ae.reset_index(drop=True),
            X_te_num_ae.reset_index(drop=True)
        ], axis=1)
        # # 5) Final Min-Max scaling over the full feature set
        # X_tr_comb.columns = X_tr_comb.columns.astype(str)
        # X_te_comb.columns = X_te_comb.columns.astype(str)
        # all_cols = X_tr_comb.columns.tolist()          # now length 8
        # scaler = MinMaxScaleTransform()
        # X_tr_final, X_te_final = scaler.transform(
        #     X_tr_comb, X_te_comb,
        #     numerical_cols=all_cols,
        #     categorical_cols=[]
        # )
        return X_tr_comb, X_te_comb, self.y_train, self.y_test


class Coverage_CombinedAE_Scaled(CoverageScalerPreprocessor):
    def __init__(self,
                cat_ae_epochs: int   = 500,
                cat_ae_dim: int      = 1,
                num_ae_epochs: int   = 500,
                num_ae_dim: int      = 2,
                comb_ae_epochs: int  = 300,
                comb_ae_dim: int     = 4,
                comb_ae_hidden_dims: tuple[int, int] = (64,32),
                num_scale: str|None  = None):
        super().__init__()
        self.cat_ae_epochs  = cat_ae_epochs
        self.cat_ae_dim     = cat_ae_dim
        self.num_ae_epochs  = num_ae_epochs
        self.num_ae_dim     = num_ae_dim
        self.comb_ae_epochs = comb_ae_epochs
        self.comb_ae_dim    = comb_ae_dim
        self.comb_ae_hidden_dims = comb_ae_hidden_dims
        self.num_scale      = num_scale
        self.dataset_name = type(self).__name__
        self.preprocess()

    def run_steps(self):
        # 1) One‑hot + categorical AE
        one_hot = OneHotTransform()
        X_tr_cat_oh, X_te_cat_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )
        cat_ae = BaseAutoencoder(
            encoding_dim=self.cat_ae_dim,
            hidden_dims=None,
            lr=0.001,
            epochs=self.cat_ae_epochs,
            batch_size=32
        )
        X_tr_cat_ae, X_te_cat_ae = cat_ae.run(
            X_tr_cat_oh, X_te_cat_oh, embedding=True,
            dataset_name=self.dataset_name
        )

        # 2) Numeric AE (skip re-scaling if already scaled)
        num_ae = BaseNumericalAutoencoder(
            encoding_dim=self.num_ae_dim,
            hidden_dims=None,
            lr=0.001,
            epochs=self.num_ae_epochs,
            batch_size=32,
            scale=self.num_scale
        )
        X_tr_num_ae, X_te_num_ae = num_ae.run(
            self.X_train_init[self.numerical_cols],
            self.X_test_init[self.numerical_cols]
        )

        # 3) Combine both embeddings
        X_tr_comb = pd.concat([
            X_tr_cat_ae.reset_index(drop=True),
            X_tr_num_ae.reset_index(drop=True)
        ], axis=1)
        X_te_comb = pd.concat([
            X_te_cat_ae.reset_index(drop=True),
            X_te_num_ae.reset_index(drop=True)
        ], axis=1)

        # 4) Final AE over the joint feature‐set
        comb_ae = BaseAutoencoder(
            encoding_dim=self.comb_ae_dim,
            hidden_dims=self.comb_ae_hidden_dims,
            lr=0.001,
            epochs=self.comb_ae_epochs,
            batch_size=32
        )
        X_tr_final, X_te_final = comb_ae.run(
            X_tr_comb, X_te_comb, embedding=True,
            dataset_name=self.dataset_name
        )
        return X_tr_final, X_te_final, self.y_train, self.y_test


class Coverage_CatAE_NumPCA_Scaled(CoverageScalerPreprocessor):
    def __init__(self, cat_ae_epochs: int= 500, ae_dim: int=1, pca_n_components: int= 2, num_scale: str|None= "standard"):
        super().__init__()
        self.cat_ae_epochs    = cat_ae_epochs
        self.cat_ae_dim       = ae_dim
        self.pca_n_components = 5
        self.num_scale        = num_scale
        self.dataset_name = type(self).__name__
        self.preprocess()

    def run_steps(self):
        # 1) One‑hot + categorical AE
        one_hot = OneHotTransform()
        X_tr_cat_oh, X_te_cat_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )
        cat_ae = BaseAutoencoder(
            encoding_dim=self.cat_ae_dim,
            hidden_dims=None,
            lr=0.001,
            epochs=self.cat_ae_epochs,
            batch_size=32
        )
        X_tr_cat_ae, X_te_cat_ae = cat_ae.run(
            X_tr_cat_oh, X_te_cat_oh, embedding=True,
            dataset_name=self.dataset_name
        )


        scaler = MinMaxScaleTransform()

        if scaler:
            X_tr_num_s, X_te_num_s = scaler.transform(
                self.X_train_init[self.numerical_cols],
                self.X_test_init[self.numerical_cols],
                numerical_cols=self.numerical_cols,
                categorical_cols=[]
            )
        else:
            X_tr_num_s = self.X_train_init[self.numerical_cols]
            X_te_num_s = self.X_test_init[self.numerical_cols]

        pca = PCA(n_components=self.pca_n_components)
        X_tr_num_pca = pd.DataFrame(
            pca.fit_transform(X_tr_num_s),
            columns=[f"PC{i+1}" for i in range(self.pca_n_components)]
        )
        X_te_num_pca = pd.DataFrame(
            pca.transform(X_te_num_s),
            columns=[f"PC{i+1}" for i in range(self.pca_n_components)]
        )
        import numpy as np
        cum_ratios = np.cumsum(pca.explained_variance_ratio_)
        print("Cumulative explained variance:", cum_ratios)
        # 3) Concatenate cat‑AE + numeric‐PCA
        X_tr_comb = pd.concat([
            X_tr_cat_ae.reset_index(drop=True),
            X_tr_num_pca.reset_index(drop=True)
        ], axis=1)
        X_te_comb = pd.concat([
            X_te_cat_ae.reset_index(drop=True),
            X_te_num_pca.reset_index(drop=True)
        ], axis=1)

        return X_tr_comb, X_te_comb, self.y_train, self.y_test
    

class Obesity_CatAE_NumPCA_Scaled(ObesityScalerPreprocessor):
    def __init__(self, cat_ae_epochs: int= 500, ae_dim: int= 1, pca_n_components: int = 2, num_scale: str|None = "standard"):
        super().__init__()
        self.cat_ae_epochs    = cat_ae_epochs
        self.cat_ae_dim       = ae_dim
        self.pca_n_components = 3
        self.num_scale        = num_scale
        self.dataset_name = type(self).__name__
        self.preprocess()

    def run_steps(self):
        # 1) One‑hot + categorical AE
        one_hot = OneHotTransform()
        X_tr_cat_oh, X_te_cat_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )
        cat_ae = BaseAutoencoder(
            encoding_dim=self.cat_ae_dim,
            hidden_dims=None,
            lr=0.001,
            epochs=self.cat_ae_epochs,
            batch_size=32
        )
        X_tr_cat_ae, X_te_cat_ae = cat_ae.run(
            X_tr_cat_oh, X_te_cat_oh, embedding=True,
            dataset_name=self.dataset_name
        )

        scaler = MinMaxScaleTransform()

        if scaler:
            X_tr_num_s, X_te_num_s = scaler.transform(
                self.X_train_init[self.numerical_cols],
                self.X_test_init[self.numerical_cols],
                numerical_cols=self.numerical_cols,
                categorical_cols=[]
            )
        else:
            X_tr_num_s = self.X_train_init[self.numerical_cols]
            X_te_num_s = self.X_test_init[self.numerical_cols]

        pca = PCA(n_components=self.pca_n_components)
        X_tr_num_pca = pd.DataFrame(
            pca.fit_transform(X_tr_num_s),
            columns=[f"PC{i+1}" for i in range(self.pca_n_components)]
        )
        X_te_num_pca = pd.DataFrame(
            pca.transform(X_te_num_s),
            columns=[f"PC{i+1}" for i in range(self.pca_n_components)]
        )
        import numpy as np
        cum_ratios = np.cumsum(pca.explained_variance_ratio_)
        print("Cumulative explained variance:", cum_ratios)
        # 3) Concatenate cat‑AE + numeric‐PCA
        X_tr_comb = pd.concat([
            X_tr_cat_ae.reset_index(drop=True),
            X_tr_num_pca.reset_index(drop=True)
        ], axis=1)
        X_te_comb = pd.concat([
            X_te_cat_ae.reset_index(drop=True),
            X_te_num_pca.reset_index(drop=True)
        ], axis=1)
        return X_tr_comb, X_te_comb, self.y_train, self.y_test
    


class TitanicSurvival_CatAE_NumPCA_Scaled(TitanicSurvivalScalerPreprocessor):
    def __init__(self,cat_ae_epochs: int= 500,ae_dim: int= 1,pca_n_components: int= 2,num_scale: str|None= "standard"):
        super().__init__()
        self.cat_ae_epochs    = cat_ae_epochs
        self.cat_ae_dim       = ae_dim
        self.pca_n_components = pca_n_components
        self.num_scale        = num_scale
        self.dataset_name = type(self).__name__
        self.preprocess()

    def run_steps(self):
        # 1) One‑hot + categorical AE
        one_hot = OneHotTransform()
        X_tr_cat_oh, X_te_cat_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols]
        )
        cat_ae = BaseAutoencoder(
            encoding_dim=self.cat_ae_dim,
            hidden_dims=None,
            lr=0.001,
            epochs=self.cat_ae_epochs,
            batch_size=32
        )
        X_tr_cat_ae, X_te_cat_ae = cat_ae.run(
            X_tr_cat_oh, X_te_cat_oh, embedding=True,
            dataset_name=self.dataset_name
        )

        scaler = MinMaxScaleTransform()

        if scaler:
            X_tr_num_s, X_te_num_s = scaler.transform(
                self.X_train_init[self.numerical_cols],
                self.X_test_init[self.numerical_cols],
                numerical_cols=self.numerical_cols,
                categorical_cols=[]
            )
        else:
            X_tr_num_s = self.X_train_init[self.numerical_cols]
            X_te_num_s = self.X_test_init[self.numerical_cols]

        pca = PCA(n_components=self.pca_n_components)
        X_tr_num_pca = pd.DataFrame(
            pca.fit_transform(X_tr_num_s),
            columns=[f"PC{i+1}" for i in range(self.pca_n_components)]
        )
        X_te_num_pca = pd.DataFrame(
            pca.transform(X_te_num_s),
            columns=[f"PC{i+1}" for i in range(self.pca_n_components)]
        )
        import numpy as np
        cum_ratios = np.cumsum(pca.explained_variance_ratio_)
        print("Cumulative explained variance:", cum_ratios)
        # 3) Concatenate cat‑AE + numeric‐PCA
        X_tr_comb = pd.concat([
            X_tr_cat_ae.reset_index(drop=True),
            X_tr_num_pca.reset_index(drop=True)
        ], axis=1)
        X_te_comb = pd.concat([
            X_te_cat_ae.reset_index(drop=True),
            X_te_num_pca.reset_index(drop=True)
        ], axis=1)
        return X_tr_comb, X_te_comb, self.y_train, self.y_test


class Obesity_CombinedAEEncoder(ObesityScalerPreprocessor):
    def __init__(self, ae_dim:int = 4, hidden_dims:list[int] | None = None, epochs:int= 100, batch_size: int= 64):
        super().__init__()
        self.ae_dim           = ae_dim
        self.hidden_dims      = hidden_dims
        self.epochs           = epochs
        self.batch_size       = batch_size
        self.dataset_name = type(self).__name__

    def run_steps(self):
        # 1) One‑hot encode categoricals
        one_hot = OneHotTransform()
        X_tr_cat_oh, X_te_cat_oh = one_hot.transform(
            self.X_train_init[self.categorical_cols],
            self.X_test_init[self.categorical_cols])

        # 2) Concatenate with numerical columns
        X_tr_comb = pd.concat([
            X_tr_cat_oh.reset_index(drop=True),
            self.X_train_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)
        X_te_comb = pd.concat([
            X_te_cat_oh.reset_index(drop=True),
            self.X_test_init[self.numerical_cols].reset_index(drop=True)
        ], axis=1)

        # 3) Autoencoder on the combined feature set
        ae = BaseAutoencoder(
            encoding_dim=self.ae_dim,
            hidden_dims=self.hidden_dims,
            lr=0.001,
            epochs=self.epochs,
            batch_size=self.batch_size
        )
        Z_tr, Z_te = ae.run(X_tr_comb, X_te_comb, embedding=True,
            dataset_name=self.dataset_name)

        # Z_tr and Z_te come back as DataFrames of shape (n_rows, ae_dim)
        return Z_tr, Z_te, self.y_train, self.y_test





__all__ = [
    "TitanicSurvival_EmbeddedAE_Scaled",
    "TitanicSurvival_OneHotAE_Scaled",
    "TitanicClass_EmbeddedAE_Scaled",
    "TitanicClass_OneHotAE_Scaled",
    "Obesity_EmbeddedAE_Scaled",
    "Obesity_OneHotAE_Scaled",
    "Coverage_EmbeddedAE_Scaled",
    "Coverage_OneHotAE_Scaled",
    "Coverage_CatAE_NumPCA_Scaled",
    "Obesity_CatAE_NumPCA_Scaled"
]
