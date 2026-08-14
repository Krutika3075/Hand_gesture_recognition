import os, time, pickle, numpy as np, torch, torch.nn as nn
from train_static import MLP, CLASSES

model = MLP()
model.load_state_dict(torch.load("static_mlp_fp32.pt"))
model.eval()

q_model = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
torch.save(q_model.state_dict(), "static_mlp_int8.pt")

Xte = np.load("static_Xte.npy"); yte = np.load("static_yte.npy")
Xte_t = torch.tensor(Xte, dtype=torch.float32)
yte_t = torch.tensor(yte)

with torch.no_grad():
    preds = q_model(Xte_t).argmax(1)
    acc = (preds == yte_t).float().mean().item()

size_kb = os.path.getsize("static_mlp_int8.pt") / 1024
times = []
for _ in range(200):
    t0 = time.perf_counter()
    q_model(Xte_t[:1])
    times.append(time.perf_counter() - t0)

print("INT8 static MLP -> accuracy:", acc, "size_kb:", size_kb, "avg_latency_ms:", np.mean(times) * 1000)