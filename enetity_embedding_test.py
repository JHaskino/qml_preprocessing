import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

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
class CategoricalScalarEmbedder(nn.Module):
    def __init__(self, categorical_info):
        """
        categorical_info: dictionary mapping each categorical column name
        to a tuple (num_categories, placeholder). (The placeholder is unused
        here but allows compatibility with other methods.)
        """
        super(CategoricalScalarEmbedder, self).__init__()
        self.models = nn.ModuleDict({
            col: SingleColumnAutoencoder(num_categories)
            for col, (num_categories, _) in categorical_info.items()
        })

    def forward(self, x):
        """
        x: dictionary with keys corresponding to categorical feature names.
           Each value is a tensor of shape [batch_size, 1] (or [batch_size])
           with integer category indices.
        Returns:
          embeddings: dict mapping feature name to tensor [batch_size, 1]
          logits: dict mapping feature name to logits [batch_size, num_categories]
        """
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
def train_scalar_embedder(model, x_train, epochs=50, batch_size=64, lr=0.001, device='cpu'):
    """
    Trains the scalar embedding model using a reconstruction objective.
    Uses CrossEntropyLoss (treating the reconstruction as a classification
    over the original categories).
    
    x_train: dictionary mapping each categorical column to a torch tensor 
             of shape [num_samples, 1] containing integer indices.
    """
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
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
            batch = {col: tensor[batch_idx].to(device) for col, tensor in x_train.items()}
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

# -----------------------------------------------------------------------------
# Main function: load dataset, train the embedding model, and combine with numerical features.
# -----------------------------------------------------------------------------
def main(epochs=50):
    # --- Dataset Loading ---
    # Assuming your dataset loader from 'src' returns four objects.
    from src import dataset_subclasses as ds
    # Use your selected preprocessor (adjust as needed)
    # preprocessor = ds.CoverageScalerPreprocessor()
    # preprocessor = ds.ObesityScalerPreprocessor()
    # preprocessor = ds.TitanicClassScalerPreprocessor()
    preprocessor = ds.TitanicSurvivalScalerPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.process_dataset()

    # --- Separate features ---
    categorical_cols = [col for col in X_train.columns if str(X_train[col].dtype) == "category"]
    numerical_cols = [col for col in X_train.columns if col not in categorical_cols]
    
    # --- Convert categorical columns to tensors ---
    # Use the .cat.codes property for columns of dtype category.
    x_train_cat = {}
    x_test_cat = {}
    categorical_info = {}
    for col in categorical_cols:
        num_categories = len(X_train[col].cat.categories)
        categorical_info[col] = (num_categories, None)
        # Convert to tensor with shape [num_samples, 1]
        x_train_cat[col] = torch.tensor(X_train[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
        x_test_cat[col] = torch.tensor(X_test[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
    
    # --- Initialize and Train the Categorical Scalar Embedder ---
    model = CategoricalScalarEmbedder(categorical_info)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = train_scalar_embedder(model, x_train_cat, epochs=epochs, batch_size=64, lr=0.001, device=device)
    
    # --- Extract Latent (Scalar) Embeddings ---
    model.eval()
    with torch.no_grad():
        train_embeddings, _ = model(x_train_cat)
        test_embeddings, _ = model(x_test_cat)
    
    # Convert each feature's embeddings to a DataFrame column.
    train_embed_dict = {col: train_embeddings[col].cpu().numpy().flatten() for col in train_embeddings}
    test_embed_dict = {col: test_embeddings[col].cpu().numpy().flatten() for col in test_embeddings}
    df_train_embed = pd.DataFrame(train_embed_dict)
    df_test_embed = pd.DataFrame(test_embed_dict)
    
    # --- Process Numerical Features ---
    scaler = StandardScaler()
    X_train_num_scaled = scaler.fit_transform(X_train[numerical_cols])
    X_test_num_scaled = scaler.transform(X_test[numerical_cols])
    df_train_num = pd.DataFrame(X_train_num_scaled, columns=numerical_cols)
    df_test_num = pd.DataFrame(X_test_num_scaled, columns=numerical_cols)
    
    # --- Concatenate Embeddings with Numerical Features ---
    X_train_combined_df = pd.concat([df_train_embed, df_train_num], axis=1)
    X_test_combined_df = pd.concat([df_test_embed, df_test_num], axis=1)
    
    print("🔍 Final Combined Feature Columns:", X_train_combined_df.columns.tolist())
    return X_train_combined_df, X_test_combined_df, y_train, y_test

# -----------------------------------------------------------------------------
# Run the main function.
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    X_train_combined_df, X_test_combined_df, y_train, y_test = main(epochs=50)
