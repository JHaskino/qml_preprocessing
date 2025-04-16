import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

class BaseAutoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim, hidden_dims):

        super().__init__()
        
        if hidden_dims is None or len(hidden_dims) == 0:
            # Simple autoencoder
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, encoding_dim)
            )
            self.decoder = nn.Sequential(
                nn.Linear(encoding_dim, input_dim),
                nn.Sigmoid()
            )
        else:
            # Deep autoencoder
            encoder_layers = []
            prev_dim = input_dim
            for h in hidden_dims:
                encoder_layers.append(nn.Linear(prev_dim, h))
                encoder_layers.append(nn.ReLU())
                prev_dim = h
            # Final layer in encoder; no activation
            encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
            self.encoder = nn.Sequential(*encoder_layers)
            
            # Build decoder
            decoder_layers = []
            prev_dim = encoding_dim
            for h in reversed(hidden_dims):
                decoder_layers.append(nn.Linear(prev_dim, h))
                decoder_layers.append(nn.ReLU())
                prev_dim = h
            decoder_layers.append(nn.Linear(prev_dim, input_dim))
            decoder_layers.append(nn.Sigmoid())
            self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def encode(self, x):
        return self.encoder(x)
    
    def train_model(self, model, X_train, X_val):
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)

        train_tensor = torch.tensor(X_train, dtype=torch.float32)
        val_tensor = torch.tensor(X_val, dtype=torch.float32)
        for epoch in range(self.epochs):
            model.train()
            idx = np.random.permutation(len(train_tensor))
            for i in range(0, len(train_tensor), self.batch_size):
                batch_idx = idx[i:i+self.batch_size]
                batch = train_tensor[batch_idx]

                optimizer.zero_grad()
                outputs = model(batch)
                loss = criterion(outputs, batch)
                loss.backward()
                optimizer.step()

            if (epoch + 1) % 100 == 0 or epoch == 0:
                model.eval()
                with torch.no_grad():
                    val_loss = criterion(model(val_tensor), val_tensor)
                print(f"Epoch {epoch+1}/{self.epochs}, Val Loss: {val_loss.item():.4f}")

        return model
    
    def encode_categorical_features(self, X_train_cat, X_test_cat, trained_model):
        with torch.no_grad():
            X_train_compressed = trained_model.encode(torch.tensor(X_train_cat, dtype=torch.float32)).numpy()
            X_test_compressed = trained_model.encode(torch.tensor(X_test_cat, dtype=torch.float32)).numpy()

        return X_train_compressed, X_test_compressed


    def combine_features(self, X_train_encoded, X_test_encoded):
        X_train = np.concatenate(X_train_encoded, self.X_train[self.numerical_cols])
        X_test = np.concatenate(X_test_encoded, self.X_test[self.numerical_cols])
        return X_train, X_test




    

def run():

    """
    
    - One hot one layer AE categorical encoder
    __init__():
        self.autoencoder = BaseAutoencoder
        self.learning_rate = 0.001
        self.encoding_dim = 2
        self.hidden_dims = None
        self.epochs = 100

    

    X_train_cat, X_test_cat = one_hot(self.X_train[categorical_cols], self.X_test[categorical_cols])

    input_dim = self.X_train.shape[1]
    autoencoder_model = self.autoencoder(input_dim=input_dim, encoding_dim=self.encoding_dim, hidden_dims=self.hidden_dims)

    trained_model = train_model(X_train_cat, X_test_cat, autoencoder_model)

    X_train_encoded, X_test_encoded = encode_categorical_features(X_train_cat, X_test_cat, trained_model)

    self.X_train, self.X_test = combine_features(X_train_encoded, X_test_encoded)

    
    - Embedding one layer AE categorical encoder
    __init__():
        self.autoencoder = BaseAutoencoder
        self.learning_rate = 0.001
        self.hidden_dims = None
        self.epochs = 100

    
    embedding_model = cat_embedding.run(self.X_train[categorical_cols], self.X_test[categorical_cols], epochs=100, batch_size=64, learning_rate=0.001)
    X_train_cat, X_test_cat = encode_categorical_features(self.X_train[categorical_cols], self.X_test[categorical_cols], embedding_model)

    input_dim = self.X_train.shape[1]
    autoencoder_model = self.autoencoder(input_dim=input_dim, encoding_dim=self.encoding_dim, hidden_dims=self.hidden_dims)

    trained_model = train_model(X_train_cat, X_test_cat, autoencoder_model)

    X_train_encoded, X_test_encoded = encode_categorical_features(X_train_cat, X_test_cat, trained_model)

    self.X_train, self.X_test = combine_features(X_train_encoded, X_test_encoded)


    - Embedding deep AE categorical encoder

    __init__():
        self.autoencoder = BaseAutoencoder
        self.learning_rate = 0.001
        self.hidden_dims = None
        self.epochs = 100

    
    embedding_model = cat_embedding.run(self.X_train[categorical_cols], self.X_test[categorical_cols], epochs=100, batch_size=64, learning_rate=0.001)
    X_train_cat, X_test_cat = encode_categorical_features(self.X_train[categorical_cols], self.X_test[categorical_cols], embedding_model)

    input_dim = self.X_train.shape[1]
    autoencoder_model = self.autoencoder(input_dim=input_dim, encoding_dim=self.encoding_dim, hidden_dims=self.hidden_dims)

    trained_model = train_model(X_train_cat, X_test_cat, autoencoder_model)

    X_train_encoded, X_test_encoded = encode_categorical_features(X_train_cat, X_test_cat, trained_model)

    self.X_train, self.X_test = combine_features(X_train_encoded, X_test_encoded)


    """


    pass

# Example main workflow using the unified model
def main():
    # Run your preprocessor from ds (assumed to be in your src module)
    from src import dataset_subclasses as ds
    # Select the appropriate preprocessor
    # preprocessor = ds.CoverageScalerPreprocessor()
    # preprocessor = ds.ObesityScalerPreprocessor()
    # preprocessor = ds.TitanicClassScalerPreprocessor()
    preprocessor = ds.TitanicSurvivalScalerPreprocessor()

    X_train, X_test, y_train, y_test = preprocessor.process_dataset()










# -----------------------------------------------------------------------------
# Single column autoencoder: learns a scalar embedding and decodes it back.
# -----------------------------------------------------------------------------
class SingleColumnAutoencoder(nn.Module):
    def __init__(self, num_categories):
        """
        For a categorical feature with num_categories values,
        this module learns an embedding (a scalar: dimension=1)
        and a decoder that maps that scalar back into logits over
        the original categories.
        """
        super(SingleColumnAutoencoder, self).__init__()
        self.embedding = nn.Embedding(num_categories, 1)  # One-dimensional embedding
        self.decoder = nn.Linear(1, num_categories)         # Decode scalar to category logits



    def forward(self, x):
        # x: tensor of integer indices of shape [batch_size]
        emb = self.embedding(x)         # shape: [batch_size, 1]
        logits = self.decoder(emb)        # shape: [batch_size, num_categories]
        return emb, logits

# -----------------------------------------------------------------------------
# Multi-column model: one autoencoder per categorical feature.
# -----------------------------------------------------------------------------
class CategoricalEmbedder(nn.Module):
    def __init__(self, X_train):
        super(CategoricalEmbedder, self).__init__()
        self.models = nn.ModuleDict()


    def init_models(self, X_train):
        models = nn.ModuleDict({
            col: SingleColumnAutoencoder(len(X_train[col].cat.categories))
            for col in X_train.columns
        })
        return models

    def forward(self, x):
        embeddings, logits = {}, {}
        for col, model in self.models.items():
            # Ensure the input is of shape [batch_size]
            col_input = x[col].squeeze(-1)
            emb, logit = model(col_input)
            embeddings[col] = emb
            logits[col] = logit
        return embeddings, logits

    # -----------------------------------------------------------------------------
    # Training function that prints loss and accuracy for each feature.
    # -----------------------------------------------------------------------------
    def train_embedder(self, model, x_train, epochs=50, batch_size=64, learning_rate=0.001):

        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()  # For classification of categories

        # All tensor values in x_train must have the same number of samples.
        num_samples = next(iter(x_train.values())).shape[0]
        num_batches = int(np.ceil(num_samples / batch_size))
        
        for epoch in range(epochs):
            model.train()
            epoch_loss = {col: 0.0 for col in x_train.keys()}
            epoch_acc = {col: 0.0 for col in x_train.keys()}
            indices = np.random.permutation(num_samples)
            
            for i in range(0, num_samples, batch_size):
                batch_idx = indices[i:i+batch_size]
                # Build a batch for each column.
                batch = {col: tensor[batch_idx] for col, tensor in x_train.items()}
                optimizer.zero_grad()
                embeddings, logits = model(batch)
                loss_total = 0.0
                for col in x_train.keys():
                    target = batch[col].squeeze(-1)  # [batch_size]
                    loss = criterion(logits[col], target)
                    loss_total += loss
                    epoch_loss[col] += loss.item()
                    preds = torch.argmax(logits[col], dim=1)
                    correct = (preds == target).sum().item()
                    epoch_acc[col] += correct / target.size(0)
                loss_total.backward()
                optimizer.step()
            
            print(f"Epoch {epoch+1}/{epochs}")
            for col in x_train.keys():
                avg_loss = epoch_loss[col] / num_batches
                avg_acc = epoch_acc[col] / num_batches
                print(f"  Feature '{col}': Loss = {avg_loss:.4f}, Accuracy = {avg_acc*100:.2f}%")
        
        return model

    def run(self, X_train, X_test, epochs=100, batch_size=64, learning_rate=0.001):
        
        for col in X_train.columns:            
            # Convert to tensor with shape [num_samples, 1]
            X_train[col] = torch.tensor(X_train[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
            X_test[col] = torch.tensor(X_test[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
        
        # Initialize and Train the Categorical Scalar Embedder
        model = self.init_models(X_train)
        
        return self.train_embedder(model, X_train, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)




import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

# =============================================================================
# Base Autoencoder for tabular features (works on one-hot encoded data)
# =============================================================================
class BaseAutoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim, hidden_dims=None):
        super().__init__()
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.hidden_dims = hidden_dims

        if hidden_dims is None or len(hidden_dims) == 0:
            # Simple autoencoder
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, encoding_dim)
            )
            self.decoder = nn.Sequential(
                nn.Linear(encoding_dim, input_dim),
                nn.Sigmoid()
            )
        else:
            # Deep autoencoder
            encoder_layers = []
            prev_dim = input_dim
            for h in hidden_dims:
                encoder_layers.append(nn.Linear(prev_dim, h))
                encoder_layers.append(nn.ReLU())
                prev_dim = h
            # Final encoder layer; no activation
            encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
            self.encoder = nn.Sequential(*encoder_layers)
            
            # Build decoder as mirror of encoder
            decoder_layers = []
            prev_dim = encoding_dim
            for h in reversed(hidden_dims):
                decoder_layers.append(nn.Linear(prev_dim, h))
                decoder_layers.append(nn.ReLU())
                prev_dim = h
            decoder_layers.append(nn.Linear(prev_dim, input_dim))
            decoder_layers.append(nn.Sigmoid())
            self.decoder = nn.Sequential(*decoder_layers)
            
        # Attributes for training parameters – to be set externally
        self.learning_rate = 0.001  
        self.epochs = 100
        self.batch_size = 64

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def encode(self, x):
        return self.encoder(x)
    
    def train_model(self, X_train, X_val):
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)

        train_tensor = torch.tensor(X_train, dtype=torch.float32)
        val_tensor = torch.tensor(X_val, dtype=torch.float32)
        for epoch in range(self.epochs):
            self.train()
            idx = np.random.permutation(len(train_tensor))
            for i in range(0, len(train_tensor), self.batch_size):
                batch_idx = idx[i:i+self.batch_size]
                batch = train_tensor[batch_idx]
                optimizer.zero_grad()
                outputs = self(batch)
                loss = criterion(outputs, batch)
                loss.backward()
                optimizer.step()
            if (epoch + 1) % 100 == 0 or epoch == 0:
                self.eval()
                with torch.no_grad():
                    val_loss = criterion(self(val_tensor), val_tensor)
                print(f"Epoch {epoch+1}/{self.epochs}, Val Loss: {val_loss.item():.4f}")
        return self
    
    def encode_categorical_features(self, X_cat, trained_model, embedding=False):
        """
        Given categorical training data and a trained model, returns
        the latent encoded version for each sample.
          - X_cat is either an np.array (if using one-hot) or a dict
            mapping column names to arrays (if using embedding).
          - If embedding==False, we assume X_cat is float (one-hot) and
            simply cast and pass through trained_model.encode().
          - If embedding==True, we assume that X_cat is a dict of integer
            arrays (or tensors) and that trained_model is an instance of a 
            categorical embedder which provides an encode(x) method.
        """
        if not embedding:
            # one-hot branch expects float input
            with torch.no_grad():
                X_encoded = trained_model.encode(torch.tensor(X_cat, dtype=torch.float32)).numpy()
        else:
            # embedding branch: X_cat is a dict keyed by column names.
            with torch.no_grad():
                X_encoded_dict = trained_model.encode(X_cat)
                # Concatenate the per-column scalar embeddings along axis=1.
                X_encoded = np.concatenate([X_encoded_dict[col].cpu().numpy() for col in sorted(X_encoded_dict.keys())], axis=1)
        return X_encoded

    def combine_features(self, X_encoded_cat, X_num):
        """
        Concatenates the categorical encoded features with the numerical features.
          - X_encoded_cat is an array of shape [num_samples, c]
          - X_num is an array of shape [num_samples, n]
        """
        return np.concatenate([X_encoded_cat, X_num], axis=1)


# =============================================================================
# One-hot encoding helper
# =============================================================================
def one_hot(X_train_cat, X_test_cat):
    oh_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    return oh_encoder.fit_transform(X_train_cat), oh_encoder.transform(X_test_cat)


# =============================================================================
# Categorical Embedding – each categorical variable is encoded as a scalar.
# =============================================================================

# Single–column model: learns a scalar embedding and decodes it.
class SingleColumnAutoencoder(nn.Module):
    def __init__(self, num_categories):
        """
        For a categorical feature with num_categories values, 
        this module learns an embedding (1D) and a decoder that
        reconstructs the category logits.
        """
        super(SingleColumnAutoencoder, self).__init__()
        self.embedding = nn.Embedding(num_categories, 1)  # 1-dimensional embedding
        self.decoder = nn.Linear(1, num_categories)         # Decode scalar to logits

    def forward(self, x):
        emb = self.embedding(x)       # [batch_size, 1]
        logits = self.decoder(emb)      # [batch_size, num_categories]
        return emb, logits

    def encode(self, x):
        # Simply return the embedding (used as the latent feature).
        return self.embedding(x)


# Multi–column embedder: builds one autoencoder per categorical column.
class CategoricalEmbedder(nn.Module):
    def __init__(self, X_train_cat):
        """
        X_train_cat: a DataFrame where each column has dtype 'category'
        """
        super(CategoricalEmbedder, self).__init__()
        self.models = nn.ModuleDict({
            col: SingleColumnAutoencoder(len(X_train_cat[col].cat.categories))
            for col in X_train_cat.columns
        })

    def forward(self, x):
        """
        x: a dict mapping column names to tensors of shape [batch_size, 1]
        Returns:
            embeddings: dict mapping column name to tensor [batch_size, 1]
            logits: dict mapping column name to tensor [batch_size, num_categories]
        """
        embeddings, logits = {}, {}
        for col, model in self.models.items():
            # Make sure input tensor is squeezed to shape [batch_size]
            col_input = x[col].squeeze(-1)
            emb, logit = model(col_input)
            embeddings[col] = emb
            logits[col] = logit
        return embeddings, logits

    def encode(self, X_cat):
        """
        X_cat: a dict mapping column names to tensors of shape [num_samples, 1] (dtype: long)
        Returns a dict of embeddings (each of shape [num_samples, 1])
        """
        self.eval()
        encoded = {}
        with torch.no_grad():
            for col, model in self.models.items():
                # Squeeze to shape [num_samples]
                encoded[col] = model.encode(X_cat[col].squeeze(-1))
        return encoded

    def train_embedder(self, X_train_cat, epochs=100, batch_size=64, learning_rate=0.001):
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        # All columns should have same number of samples.
        num_samples = next(iter(X_train_cat.values())).shape[0]
        num_batches = int(np.ceil(num_samples / batch_size))
        for epoch in range(epochs):
            self.train()
            epoch_loss = {col: 0.0 for col in X_train_cat.keys()}
            epoch_acc = {col: 0.0 for col in X_train_cat.keys()}
            indices = np.random.permutation(num_samples)
            for i in range(0, num_samples, batch_size):
                batch_idx = indices[i:i+batch_size]
                batch = {col: tensor[batch_idx] for col, tensor in X_train_cat.items()}
                optimizer.zero_grad()
                _, logits = self.forward(batch)
                loss_total = 0.0
                for col in X_train_cat.keys():
                    target = batch[col].squeeze(-1)
                    loss = criterion(logits[col], target)
                    loss_total += loss
                    epoch_loss[col] += loss.item()
                    preds = torch.argmax(logits[col], dim=1)
                    correct = (preds == target).sum().item()
                    epoch_acc[col] += correct / target.size(0)
                loss_total.backward()
                optimizer.step()
            print(f"Embedding Epoch {epoch+1}/{epochs}")
            for col in X_train_cat.keys():
                avg_loss = epoch_loss[col] / num_batches
                avg_acc = epoch_acc[col] / num_batches
                print(f"  Feature '{col}': Loss = {avg_loss:.4f}, Accuracy = {avg_acc*100:.2f}%")
        return self

    def run(self, X_train_cat, X_test_cat, epochs=100, batch_size=64, learning_rate=0.001):
        """
        X_train_cat and X_test_cat: DataFrames with dtype 'category' for each column.
        This method converts each column to codes (torch.long tensors), trains the embedder,
        and returns the trained model.
        """
        # Convert each categorical column to tensor of shape [num_samples, 1]
        X_train_tensors = {}
        X_test_tensors = {}
        for col in X_train_cat.columns:
            X_train_tensors[col] = torch.tensor(X_train_cat[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
            X_test_tensors[col] = torch.tensor(X_test_cat[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
        self.train_embedder(X_train_tensors, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
        return self, X_train_tensors, X_test_tensors


# =============================================================================
# Main Run Function
# =============================================================================
def run():
    """
    This function demonstrates three different pipelines:
    
    1. One-hot + one layer AE categorical encoder.
    2. Embedding (one-layer AE) categorical encoder.
    3. Embedding deep AE categorical encoder.
    
    The steps are:
      - Load dataset via ds.preprocesser.process_dataset().
      - Separate categorical and numerical columns.
      - For categorical features, either:
         (a) one-hot encode them, or
         (b) use the CategoricalEmbedder to obtain scalar embeddings.
      - Train an autoencoder using BaseAutoencoder on the categorical inputs.
      - Use BaseAutoencoder.encode_categorical_features to compute the compressed (latent) representation.
      - Combine these features with scaled numerical features.
    
    Adjust self.autoencoder, self.learning_rate, self.encoding_dim, self.hidden_dims, self.epochs
    as desired.
    """
    # ---- Load dataset via the preprocessor (from src.dataset_subclasses) ----
    from src import dataset_subclasses as ds
    # Uncomment desired preprocessor:
    # preprocessor = ds.CoverageScalerPreprocessor()
    # preprocessor = ds.ObesityScalerPreprocessor()
    # preprocessor = ds.TitanicClassScalerPreprocessor()
    preprocessor = ds.TitanicSurvivalScalerPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.process_dataset()
    
    # ---- Separate numerical and categorical features ----
    categorical_cols = [col for col in X_train.columns if str(X_train[col].dtype) == "category"]
    numerical_cols = [col for col in X_train.columns if col not in categorical_cols]
    
    # ---- Process Numerical Features: Scale them ----
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_train[numerical_cols])
    X_test_num = scaler.transform(X_test[numerical_cols])
    
    # ---- Choose categorical encoding method ----
    # Set parameters (can be configured as desired)
    encoding_dim = 2
    hidden_dims = None  # For a one-layer (shallow) autoencoder; change as needed
    epochs = 100
    learning_rate = 0.001
    
    # --- Option A: One-Hot + Autoencoder ---
    # Uncomment to use one-hot encoding approach:
    #X_train_cat_oh, X_test_cat_oh = one_hot(X_train[categorical_cols], X_test[categorical_cols])
    #input_dim = X_train_cat_oh.shape[1]
    #autoencoder_model = BaseAutoencoder(input_dim=input_dim, encoding_dim=encoding_dim, hidden_dims=hidden_dims)
    #autoencoder_model.learning_rate = learning_rate
    #autoencoder_model.epochs = epochs
    #trained_model = autoencoder_model.train_model(X_train_cat_oh, X_test_cat_oh)
    #X_train_encoded_cat = autoencoder_model.encode_categorical_features(X_train_cat_oh, trained_model, embedding=False)
    
    # --- Option B: Embedding + Autoencoder (shallow AE) ---
    # Uncomment to use embedding-based approach:
    cat_embedder = CategoricalEmbedder(X_train[categorical_cols])
    trained_embedder, X_train_cat_t, X_test_cat_t = cat_embedder.run(X_train[categorical_cols], X_test[categorical_cols],epochs=epochs, batch_size=64, learning_rate=learning_rate)
    # Now use the embedder's encode method to obtain scalar embeddings.
    X_train_encoded_cat = BaseAutoencoder(0, encoding_dim, hidden_dims).encode_categorical_features(X_train_cat_t, trained_embedder, embedding=True)
    
    # --- Option C: Embedding + Deep Autoencoder ---
    # (This option would first embed as in Option B, then additionally compress via a deeper autoencoder.)
    # Uncomment to use deep autoencoder on top of the embedded outputs:
    #cat_embedder = CategoricalEmbedder(X_train[categorical_cols])
    #trained_embedder, X_train_cat_t, X_test_cat_t = cat_embedder.run(X_train[categorical_cols], X_test[categorical_cols],
    #                                                                  epochs=epochs, batch_size=64, learning_rate=learning_rate)
    ## Get initial embeddings
    #X_cat_embedded = BaseAutoencoder(0, encoding_dim, hidden_dims).encode_categorical_features(X_train_cat_t, trained_embedder, embedding=True)
    #input_dim = X_cat_embedded.shape[1]
    #autoencoder_model = BaseAutoencoder(input_dim=input_dim, encoding_dim=encoding_dim, hidden_dims=[64, 32])  # deep AE
    #autoencoder_model.learning_rate = learning_rate
    #autoencoder_model.epochs = epochs
    #trained_model = autoencoder_model.train_model(X_cat_embedded, X_cat_embedded)
    #X_train_encoded_cat = autoencoder_model.encode_categorical_features(X_cat_embedded, trained_model, embedding=False)
    
    # ---- Combine with Numerical Features ----
    X_train_combined = BaseAutoencoder(0, encoding_dim, hidden_dims).combine_features(X_train_encoded_cat, X_train_num)
    X_test_combined = BaseAutoencoder(0, encoding_dim, hidden_dims).combine_features(X_train_encoded_cat, X_test_num)
    
    print("🔍 Final Combined Feature Columns:", list(range(X_train_combined.shape[1])))
    return X_train_combined, X_test_combined, y_train, y_test

    
if __name__ == '__main__':
    run()
