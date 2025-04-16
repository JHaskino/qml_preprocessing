import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

class FlexibleAutoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim=2, hidden_dims=None):
        """
        Flexible Autoencoder that can act as a simple or deep autoencoder.
        
        Parameters:
            input_dim (int): Dimension of the input features.
            encoding_dim (int): Size of the latent representation.
            hidden_dims (list or tuple, optional): 
                A list (or tuple) of integers specifying the number of units in each hidden layer.
                If None or empty list, then a simple autoencoder (one linear layer) is used.
                If provided, a deep autoencoder is built.
        """
        super(FlexibleAutoencoder, self).__init__()
        
        if hidden_dims is None or len(hidden_dims) == 0:
            # Simple autoencoder: one linear layer for the encoder (no activation) and one for the decoder
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, encoding_dim)
            )
            self.decoder = nn.Sequential(
                nn.Linear(encoding_dim, input_dim),
                nn.Sigmoid()  # use sigmoid if inputs are in [0,1]
            )
        else:
            # Deep autoencoder: build encoder layers with activations
            encoder_layers = []
            prev_dim = input_dim
            for h in hidden_dims:
                encoder_layers.append(nn.Linear(prev_dim, h))
                encoder_layers.append(nn.ReLU())
                prev_dim = h
            # Final layer in encoder; no activation so that we do not kill negative signals
            encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
            self.encoder = nn.Sequential(*encoder_layers)
            
            # Build decoder by reversing the hidden dimensions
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

def train_model(model, X_train, X_val, epochs=500, batch_size=64, lr=0.001, device='cpu'):
    model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)

    for epoch in range(epochs):
        model.train()
        idx = np.random.permutation(len(train_tensor))
        for i in range(0, len(train_tensor), batch_size):
            batch_idx = idx[i:i+batch_size]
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
            print(f"Epoch {epoch+1}/{epochs}, Val Loss: {val_loss.item():.4f}")

    return model

# Example main workflow using the unified model
def main(encoding_dim, epochs, hidden_dims=None):
    # Run your preprocessor from ds (assumed to be in your src module)
    from src import dataset_subclasses as ds
    # Select the appropriate preprocessor
    # preprocessor = ds.CoverageScalerPreprocessor()
    # preprocessor = ds.ObesityScalerPreprocessor()
    # preprocessor = ds.TitanicClassScalerPreprocessor()
    preprocessor = ds.TitanicSurvivalScalerPreprocessor()

    X_train, X_test, y_train, y_test = preprocessor.process_dataset()

    # Separate features into categorical and numerical
    categorical_cols = [col for col in X_train.columns if str(X_train[col].dtype) == "category"]
    numerical_cols = [col for col in X_train.columns if col not in categorical_cols]

    # One-hot encode the categorical features
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_train_cat_ohe = ohe.fit_transform(X_train[categorical_cols])
    X_test_cat_ohe = ohe.transform(X_test[categorical_cols])

    # Define and train the autoencoder for categorical data
    input_dim = X_train_cat_ohe.shape[1]
    autoencoder = FlexibleAutoencoder(input_dim=input_dim, encoding_dim=encoding_dim, hidden_dims=hidden_dims)
    
    # Train the model
    trained_model = train_model(autoencoder, X_train_cat_ohe, X_test_cat_ohe, epochs=epochs)
    
    # Get compressed features
    with torch.no_grad():
        X_train_compressed = trained_model.encode(torch.tensor(X_train_cat_ohe, dtype=torch.float32)).numpy()
        X_test_compressed = trained_model.encode(torch.tensor(X_test_cat_ohe, dtype=torch.float32)).numpy()

    X_train_num = X_train[numerical_cols]
    X_test_num = X_test[numerical_cols]

    # Concatenate the compressed categorical features with the scaled numerical features
    X_train_combined = np.concatenate([X_train_compressed, X_train_num], axis=1)
    X_test_combined = np.concatenate([X_test_compressed, X_test_num], axis=1)

    # Create DataFrames for output
    cat_dim = X_train_compressed.shape[1]
    compressed_cat_cols = [f"cat_embed_{i}" for i in range(cat_dim)]
    combined_cols = compressed_cat_cols + numerical_cols

    X_train_combined_df = pd.DataFrame(X_train_combined, columns=combined_cols)
    X_test_combined_df = pd.DataFrame(X_test_combined, columns=combined_cols)

    print("🔍 Compressed + numerical columns:", X_train_combined_df.columns.tolist())
    return X_train_combined_df, X_test_combined_df, y_train, y_test
