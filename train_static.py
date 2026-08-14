import os, glob, time, numpy as np, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

DATA_DIR = "data/static"
CLASSES = sorted(os.listdir(DATA_DIR))

def load():
    X, y = [], []
    for i, c in enumerate(CLASSES):
        for f in glob.glob(os.path.join(DATA_DIR, c, "*.npy")):
            X.append(np.load(f))
            y.append(i)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

class MLP(nn.Module):
    def __init__(self, in_dim=69, n_classes=len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, n_classes))
    def forward(self, x): return self.net(x)

def main():
    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    Xtr, Xval, ytr, yval = train_test_split(Xtr, ytr, test_size=0.15, stratify=ytr, random_state=42)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xval = scaler.transform(Xval)
    Xte = scaler.transform(Xte)
    print("feature range after scaling -> min:", Xtr.min(), "max:", Xtr.max())

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
    Xval_t, yval_t = torch.tensor(Xval, dtype=torch.float32), torch.tensor(yval)
    Xte_t, yte_t = torch.tensor(Xte, dtype=torch.float32), torch.tensor(yte)

    best_val, best_state, patience, bad = 0, None, 30, 0
    for epoch in range(300):
        model.train()
        opt.zero_grad()
        out = model(Xtr_t)
        loss = lossf(out, ytr_t)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_acc = (model(Xval_t).argmax(1) == yval_t).float().mean().item()
        if epoch % 20 == 0:
            print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.3f}")
        if val_acc > best_val:
            best_val, best_state, bad = val_acc, model.state_dict(), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    print("best val accuracy:", best_val, "at epoch", epoch)

    model.eval()
    with torch.no_grad():
        preds = model(Xte_t).argmax(1)
        acc = (preds == yte_t).float().mean().item()
    print("classes:", CLASSES)
    print("test accuracy:", acc)
    print("confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(yte, preds.numpy()))
    print("train samples per class:", {CLASSES[i]: int((ytr==i).sum()) for i in range(len(CLASSES))})

    import pickle
    with open("static_scaler.pkl", "wb") as f: pickle.dump(scaler, f)
    np.save("static_Xte.npy", Xte); np.save("static_yte.npy", yte)

    torch.save(model.state_dict(), "static_mlp_fp32.pt")
    size_kb = os.path.getsize("static_mlp_fp32.pt") / 1024
    print("model size (KB):", size_kb)

    # latency
    model_traced = torch.jit.trace(model, Xte_t[:1])
    times = []
    for _ in range(200):
        t0 = time.perf_counter()
        model_traced(Xte_t[:1])
        times.append(time.perf_counter() - t0)
    print("avg latency (ms):", np.mean(times) * 1000)

if __name__ == "__main__":
    main()