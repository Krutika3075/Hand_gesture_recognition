import os, glob, time, numpy as np, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

DATA_DIR = "data/dynamic"
CLASSES = sorted(os.listdir(DATA_DIR))

def load():
    X, y = [], []
    for i, c in enumerate(CLASSES):
        for f in glob.glob(os.path.join(DATA_DIR, c, "*.npy")):
            X.append(np.load(f))  # (WINDOW, 63)
            y.append(i)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

class TCN(nn.Module):
    def __init__(self, in_ch=69, n_classes=len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=3, padding=1, dilation=1), nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=2, dilation=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Linear(32, n_classes)
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()
    def forward(self, x):  # x: (B, T, C) -> (B, C, T)
        x = x.transpose(1, 2)
        x = self.quant(x)
        x = self.net(x).squeeze(-1)
        x = self.fc(x)
        x = self.dequant(x)
        return x

def main():
    X, y = load()  # X: (N, WINDOW, 69)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    Xtr, Xval, ytr, yval = train_test_split(Xtr, ytr, test_size=0.15, stratify=ytr, random_state=42)

    N, W, F = Xtr.shape
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr.reshape(-1, F)).reshape(N, W, F)
    Xval = scaler.transform(Xval.reshape(-1, F)).reshape(Xval.shape[0], W, F)
    Xte = scaler.transform(Xte.reshape(-1, F)).reshape(Xte.shape[0], W, F)

    model = TCN()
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

    import pickle
    with open("dynamic_scaler.pkl", "wb") as f: pickle.dump(scaler, f)
    np.save("dynamic_Xte.npy", Xte); np.save("dynamic_yte.npy", yte)

    torch.save(model.state_dict(), "dynamic_tcn_fp32.pt")
    size_kb = os.path.getsize("dynamic_tcn_fp32.pt") / 1024
    print("model size (KB):", size_kb)

    model_traced = torch.jit.trace(model, Xte_t[:1])
    times = []
    for _ in range(200):
        t0 = time.perf_counter()
        model_traced(Xte_t[:1])
        times.append(time.perf_counter() - t0)
    print("avg latency (ms):", np.mean(times) * 1000)

if __name__ == "__main__":
    main()