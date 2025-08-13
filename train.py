# train.py
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from model import SimpleANN
from preprocess import prepare_data

MODEL_PATH = "model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train():
    X_train, X_test, y_train, y_test = prepare_data()
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)

    model = SimpleANN(input_dim=X_train.shape[1]).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = 0.0
    epochs = 50
    for epoch in range(1, epochs+1):
        model.train()
        epoch_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        # validation on test split
        model.eval()
        with torch.no_grad():
            val_logits = model(X_test.to(DEVICE))
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
            val_preds = (val_probs >= 0.5).astype(int)
            y_test_np = y_test.cpu().numpy()
            acc = accuracy_score(y_test_np, val_preds)
            prec, rec, f1, _ = precision_recall_fscore_support(y_test_np, val_preds, average='binary', zero_division=0)
            try:
                auc = roc_auc_score(y_test_np, val_probs)
            except ValueError:
                auc = 0.0

        if auc > best_val_auc:
            best_val_auc = auc
            torch.save(model.state_dict(), MODEL_PATH)
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs} loss={np.mean(epoch_losses):.4f} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} auc={auc:.4f}")

    print(f"Training finished. Best val AUC: {best_val_auc:.4f}. Saved model -> {MODEL_PATH}")

if __name__ == "__main__":
    train()
