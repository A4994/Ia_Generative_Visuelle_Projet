"""CNN de référence, métriques et entraînement."""
import copy, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score, precision_score, roc_auc_score
from .data import *

results, store = [], {}

class SmallCNN(nn.Module):
    def __init__(self, C, K, width=None):
        super().__init__(); width = width or CLF_WIDTH
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2))
        self.body = nn.Sequential(blk(C, width), blk(width, 2 * width), blk(2 * width, 4 * width), blk(4 * width, 8 * width))
        self.drop = nn.Dropout(0.3); self.fc = nn.Linear(8 * width, K)
    def features(self, x):
        x = pm1(x)
        if CLF_DOWN > 1: x = F.avg_pool2d(x, CLF_DOWN)
        return self.body(x).mean((2, 3))
    def forward(self, x):  return self.fc(self.drop(self.features(x)))

@torch.no_grad()
def predict_proba(model, X, bs=512):
    model.eval(); out = []
    for i in range(0, len(X), bs): out.append(F.softmax(model(X[i:i + bs].to(device)), 1).cpu())
    return torch.cat(out).numpy()

@torch.no_grad()
def extract_features(model, X, bs=512):
    model.eval(); out = []
    for i in range(0, len(X), bs): out.append(model.features(X[i:i + bs].to(device)).cpu())
    return torch.cat(out).numpy()

def metrics(y_true, proba, rare=None):
    rare = RARE_CLASS if rare is None else rare
    y_true = np.asarray(y_true); pred = proba.argmax(1); yr = (y_true == rare).astype(int); pr = (pred == rare).astype(int)
    return dict(acc=float((pred == y_true).mean()),
                bal_acc=float(balanced_accuracy_score(y_true, pred)),
                macro_f1=float(f1_score(y_true, pred, average="macro", labels=list(range(K)), zero_division=0)),
                rare_recall=float(recall_score(yr, pr, zero_division=0)),
                rare_precision=float(precision_score(yr, pr, zero_division=0)),
                rare_f1=float(f1_score(yr, pr, zero_division=0)),
                rare_auc=float(roc_auc_score(yr, proba[:, rare])) if 0 < yr.sum() < len(yr) else float("nan"))

def train_classifier(X, y, Xval, yval, epochs=None, seed=0, class_weight=False, select="val", lr=2e-3, bs=128):
    """select='val' : garde l'époque au meilleur bal_acc de validation ; 'last' : dernière époque (pas de lecture de val)."""
    epochs = epochs or CLF_EPOCHS
    set_seed(seed)
    model = SmallCNN(C, K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(len(X) / bs))
    w = None
    if class_weight:
        cnt = torch.bincount(y, minlength=K).float(); w = (cnt.sum() / (K * cnt.clamp(min=1))).sqrt().to(device)
    best, best_state = -1, None; t_start = time.time()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            xb, yb = augment(X[idx].to(device)), y[idx].to(device)
            loss = F.cross_entropy(model(xb), yb, weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep == 0 and seed == SEEDS[0]: print(f"   (1re époque classifieur : {time.time()-t_start:.0f}s -> ~{(time.time()-t_start)*epochs/60:.1f} min par entraînement)")
        if select == "val":
            s = metrics(yval.numpy(), predict_proba(model, Xval))["bal_acc"]
            if s > best: best, best_state = s, copy.deepcopy(model.state_dict())
    if select == "val" and best_state is not None: model.load_state_dict(best_state)
    return model.eval()

def run_config(method, n_syn, seed, Xextra=None, class_weight=False, select="val", X_base=None, y_base=None, yextra=None):
    """Entraîne un classifieur sur (train réel + extra synthétique) et évalue sur le TEST réel."""
    Xb = Xtr if X_base is None else X_base; yb = ytr if y_base is None else y_base
    if Xextra is not None and len(Xextra) > 0:
        ye = torch.full((len(Xextra),), RARE_CLASS) if yextra is None else yextra
        Xb = torch.cat([Xb, Xextra]); yb = torch.cat([yb, ye])
    model = train_classifier(Xb, yb, Xva, yva, seed=seed, class_weight=class_weight, select=select)
    p = predict_proba(model, Xte); m = metrics(yte.numpy(), p)
    results.append(dict(method=method, n_syn=n_syn, seed=seed, **m)); store[(method, n_syn, seed)] = p
    return model
