"""Curriculum learning on CIFAR-10 (Hacohen & Weinshall 2019).
Compares: vanilla, transfer-scored curriculum (Inception), lambda-scored curriculum.
Difficulty: higher = harder.  For lambda: higher lambda = closer to boundary = harder.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
import torchvision, torchvision.transforms as T
import matplotlib.pyplot as plt

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"using device: {DEV}")
ITERS, BS, N = 14000, 100, 50000
EVAL_EVERY = 100                       # record test acc every k iters
PACE = dict(start=0.10, inc=1.9, step=1000)   # fixed exponential pacing

tf = T.Compose([T.ToTensor(), T.Normalize((.4914,.4822,.4465), (.247,.243,.262))])
train = torchvision.datasets.CIFAR10("./data", True, tf, download=True)
test  = torchvision.datasets.CIFAR10("./data", False, tf, download=True)
labels = np.array(train.targets)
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

def order_by(diff):                       # sort easy->hard, class-balanced
    cols = [np.where(labels==k)[0][np.argsort(diff[labels==k])] for k in range(10)]
    out = []
    for i in range(max(map(len,cols))):
        out += [c[i] for c in cols if i < len(c)]
    return np.array(out)

# ----- difficulty scores (higher = harder) -----
@torch.no_grad()
def transfer_diff():                       # paper's transfer scoring via Inception
    inc = torchvision.models.inception_v3(weights="IMAGENET1K_V1")
    inc.fc = nn.Identity(); inc.eval().to(DEV)   # penultimate features (2048-d)
    itf = T.Compose([T.Resize(299), T.ToTensor(),
                     T.Normalize((.485,.456,.406), (.229,.224,.225))])
    raw = torchvision.datasets.CIFAR10("./data", True, itf, download=True)
    feats, ys = [], []
    from tqdm import tqdm
    for x,y in tqdm(DataLoader(raw, 128)):
        feats.append(inc(x.to(DEV)).cpu().numpy()); ys.append(y.numpy())
    feats, ys = np.concatenate(feats), np.concatenate(ys)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(feats, ys)   # classifier on feats
    p = clf.predict_proba(feats)[np.arange(len(ys)), ys]            # P(true class)
    return -np.log(np.clip(p, 1e-12, 1))

def lambda_diff():                         # higher lambda = harder -> use directly
    lam = np.asarray(torch.load("./lambda_cifar10.pt", map_location="cpu")).flatten()
    assert len(lam)==N, f"{len(lam)} != {N}"
    return lam

# ----- training (returns learning curve: list of (iter, test_acc)) -----
def train_model(order=None):
    m = net(); opt = torch.optim.SGD(m.parameters(), 0.05, momentum=0.9, weight_decay=5e-4)
    rng = np.random.RandomState(0); m.train(); curve = []
    for it in range(ITERS):
        for g in opt.param_groups: g["lr"] = lr(it)
        if order is None:                  # vanilla: uniform batch
            idx = rng.choice(N, BS)
        else:                              # curriculum: first g(it) easiest
            size = max(BS, int(min(PACE["start"]*PACE["inc"]**(it//PACE["step"]), 1)*N))
            idx = rng.choice(order[:size], BS)
        x = torch.stack([train[j][0] for j in idx]).to(DEV)
        y = torch.tensor([train[j][1] for j in idx]).to(DEV)
        opt.zero_grad(); F.cross_entropy(m(x), y).backward(); opt.step()
        if (it+1) % EVAL_EVERY == 0:
            curve.append((it+1, acc(m))); m.train()
    return curve

def repeat(order):                          # single run -> (iters, acc)
    runs = train_model(order)
    return np.array([c[0] for c in runs]), np.array([c[1] for c in runs])

def plot(results):                          # learning curves only
    colors = {"vanilla":"black", "curriculum":"blue", "dsv":"green"}
    plt.figure(figsize=(7,4))
    for name,(its,acc) in results.items():
        plt.plot(its, acc, color=colors[name], label=name, lw=1)
    plt.xlabel("Batch Number"); plt.ylabel("Top-1 Accuracy"); plt.legend()
    plt.savefig("curriculum_plot.png", dpi=150, bbox_inches="tight")
    print("saved curriculum_plot.png")

if __name__ == "__main__":
    diff = transfer_diff()                                   # score once via Inception
    results = {
        "vanilla":    repeat(None),
        "curriculum": repeat(order_by(diff)),                # their paper (transfer)
        "dsv":        repeat(order_by(lambda_diff())),       # your DSV lambda
    }
    plot(results)