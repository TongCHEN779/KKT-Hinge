"""Curriculum learning on CIFAR-10 (Hacohen & Weinshall 2019).
Compares: vanilla, transfer-scored curriculum (Inception), lambda-scored curriculum.
Difficulty: higher = harder.  For lambda: higher lambda = closer to boundary = harder.

SMOKE=True  -> tiny subset + few iters, to validate the pipeline end-to-end.
SMOKE=False -> full run for the cluster.
"""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.linear_model import LogisticRegression
import torchvision, torchvision.transforms as T
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SMOKE = False                                   # <-- flip to False on the cluster
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("using device:", DEV, "| SMOKE:", SMOKE)

SUBSET    = 2000   if SMOKE else None          # train images used (None = all 50k)
TEST_SUB  = 1000   if SMOKE else None          # test images used for eval
ITERS     = 300    if SMOKE else 14000
EVAL_EVERY = 50    if SMOKE else 100
INC_BS    = 64                                 # Inception batch (small for low VRAM)
BS = 100
PACE = dict(start=0.10, inc=1.9, step=1000)    # fixed exponential pacing
LAMBDA_PT = "./result_cifar10.pt"
LAMBDA_KEY = "c"                               # <-- dict field holding per-example lambda (set after inspecting)
CACHE = f"scores_{'smoke' if SMOKE else 'full'}.pt"

# ----- data (subset stays aligned across data / lambda / scores) -----
tf = T.Compose([T.ToTensor(), T.Normalize((.4914,.4822,.4465), (.247,.243,.262))])
train_full = torchvision.datasets.CIFAR10("./data", True, tf, download=True)
test_full  = torchvision.datasets.CIFAR10("./data", False, tf, download=True)
rng0 = np.random.RandomState(0)
SUB = rng0.choice(len(train_full), SUBSET, replace=False) if SUBSET else np.arange(len(train_full))
TSUB = rng0.choice(len(test_full), TEST_SUB, replace=False) if TEST_SUB else np.arange(len(test_full))
train = Subset(train_full, SUB)
test  = Subset(test_full, TSUB)
labels = np.array(train_full.targets)[SUB]     # labels aligned to SUB order
N = len(SUB)
test_loader = DataLoader(test, 256)

def net():
    return nn.Sequential(
        nn.Conv2d(3,32,3,1,1), nn.ReLU(), nn.Conv2d(32,32,3,1,1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32,64,3,1,1), nn.ReLU(), nn.Conv2d(64,64,3,1,1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(.5), nn.Linear(64*8*8,256), nn.ReLU(), nn.Linear(256,10)
    ).to(DEV)

def lr(it): return 0.05 * 0.5 ** (it // 4000)

def acc(m):
    m.eval(); c = 0
    with torch.no_grad():
        for x,y in test_loader: c += (m(x.to(DEV)).argmax(1).cpu()==y).sum().item()
    return c/len(test)

def order_by(diff):                       # sort easy->hard, class-balanced (indices into SUB)
    cols = [np.where(labels==k)[0][np.argsort(diff[labels==k])] for k in range(10)]
    out = []
    for i in range(max(map(len,cols))):
        out += [c[i] for c in cols if i < len(c)]
    return np.array(out)

# ----- difficulty scores (higher = harder), aligned to SUB -----
@torch.no_grad()
def transfer_diff():                       # paper's transfer scoring via Inception
    inc = torchvision.models.inception_v3(weights="IMAGENET1K_V1")
    inc.fc = nn.Identity(); inc.eval().to(DEV)
    itf = T.Compose([T.Resize(299), T.ToTensor(),
                     T.Normalize((.485,.456,.406), (.229,.224,.225))])
    raw = Subset(torchvision.datasets.CIFAR10("./data", True, itf, download=True), SUB)
    feats, ys = [], []
    for x,y in DataLoader(raw, INC_BS, num_workers=0, pin_memory=True):
        feats.append(inc(x.to(DEV)).cpu().numpy()); ys.append(y.numpy())
    feats, ys = np.concatenate(feats), np.concatenate(ys)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(feats, ys)
    p = clf.predict_proba(feats)[np.arange(len(ys)), ys]            # P(true class)
    return -np.log(np.clip(p, 1e-12, 1))

def lambda_diff():                         # higher lambda = harder -> use directly
    obj = torch.load(LAMBDA_PT, map_location="cpu", weights_only=False)
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.ndim == 0:
        obj = obj.item()                   # unwrap 0-d object array
    if isinstance(obj, dict):
        print("lambda file fields:")       # diagnostic: find the (50000,) float field
        for k, v in obj.items():
            try: print(f"  {k:16s} shape={np.asarray(v).shape} dtype={np.asarray(v).dtype}")
            except Exception: print(f"  {k:16s} {type(v).__name__}")
        obj = obj[LAMBDA_KEY]              # <-- set LAMBDA_KEY at top to the right field
    lam = np.asarray(obj).astype(np.float64).flatten()
    assert len(lam) == len(train_full), (
        f"lambda length {len(lam)} != {len(train_full)}. Pick the (50000,) field via "
        f"LAMBDA_KEY (see printout above). If it's a binary/relabeled subset, the data "
        f"doesn't align with full 10-class CIFAR-10 and needs an index mapping.")
    return lam[SUB]                        # subset to match SUB order

# ----- training (returns learning curve: list of (iter, test_acc)) -----
def train_model(order=None):
    m = net(); opt = torch.optim.SGD(m.parameters(), 0.05, momentum=0.9, weight_decay=5e-4)
    rng = np.random.RandomState(0); m.train(); curve = []
    for it in range(ITERS):
        for g in opt.param_groups: g["lr"] = lr(it)
        if order is None:
            idx = rng.choice(N, BS)
        else:
            size = max(BS, int(min(PACE["start"]*PACE["inc"]**(it//PACE["step"]), 1)*N))
            idx = rng.choice(order[:size], BS)
        x = torch.stack([train[j][0] for j in idx]).to(DEV)
        y = torch.tensor([train[j][1] for j in idx]).to(DEV)
        opt.zero_grad(); F.cross_entropy(m(x), y).backward(); opt.step()
        if (it+1) % EVAL_EVERY == 0:
            curve.append((it+1, acc(m))); m.train()
    return np.array([c[0] for c in curve]), np.array([c[1] for c in curve])

def plot(results):
    colors = {"vanilla":"black", "curriculum":"blue", "dsv":"green"}
    plt.figure(figsize=(7,4))
    for name,(its,a) in results.items():
        plt.plot(its, a, color=colors[name], label=name, lw=1)
    plt.xlabel("Batch Number"); plt.ylabel("Top-1 Accuracy"); plt.legend()
    plt.savefig("curriculum_plot.png", dpi=150, bbox_inches="tight")
    print("saved curriculum_plot.png")

if __name__ == "__main__":
    if os.path.exists(CACHE):              # score once, then reuse
        diff = torch.load(CACHE, weights_only=False); print("loaded cached scores:", CACHE)
    else:
        diff = transfer_diff(); torch.save(diff, CACHE); print("saved scores:", CACHE)
    results = {
        "vanilla":    train_model(None),
        "curriculum": train_model(order_by(diff)),           # their paper (transfer)
        "dsv":        train_model(order_by(lambda_diff())),  # your DSV lambda
    }
    plot(results)
    for k,(_,a) in results.items(): print(f"{k}: final acc = {a[-1]:.4f}")