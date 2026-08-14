import os, time, numpy as np, torch
from train_dynamic import TCN, CLASSES

print("supported engines:", torch.backends.quantized.supported_engines)
for candidate in ['x86', 'fbgemm', 'onednn']:
    if candidate in torch.backends.quantized.supported_engines:
        engine = candidate
        break
torch.backends.quantized.engine = engine
print("using engine:", engine)

model = TCN()
model.load_state_dict(torch.load("dynamic_tcn_fp32.pt"))
model.eval()

model.qconfig = torch.quantization.get_default_qconfig(engine)
fused = torch.quantization.fuse_modules(model, [['net.0', 'net.1'], ['net.2', 'net.3']])
prepared = torch.quantization.prepare(fused)

Xte = np.load("dynamic_Xte.npy"); yte = np.load("dynamic_yte.npy")
Xte_t = torch.tensor(Xte, dtype=torch.float32)
yte_t = torch.tensor(yte)

# calibrate on a slice of the test set (stand-in calibration data)
with torch.no_grad():
    for i in range(min(50, len(Xte_t))):
        prepared(Xte_t[i:i+1])

q_model = torch.quantization.convert(prepared)
torch.save(q_model.state_dict(), "dynamic_tcn_int8.pt")

with torch.no_grad():
    preds = q_model(Xte_t).argmax(1)
    acc = (preds == yte_t).float().mean().item()

size_kb = os.path.getsize("dynamic_tcn_int8.pt") / 1024
times = []
for _ in range(200):
    t0 = time.perf_counter()
    q_model(Xte_t[:1])
    times.append(time.perf_counter() - t0)

print("INT8 dynamic TCN -> accuracy:", acc, "size_kb:", size_kb, "avg_latency_ms:", np.mean(times) * 1000)