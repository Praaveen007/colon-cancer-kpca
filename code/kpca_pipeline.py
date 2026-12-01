"""KPCA + FPO pipeline for colon cancer microarray classification (Alon colon data).

Pipeline (every step fitted on the training folds only, so there is no test leakage):
  log2 + per-patient z-score -> Kernel PCA (RBF, 40 components; gamma = 0.01 x 100 / median
  squared distance, i.e. the kernel width is set relative to the data scale - a raw gamma of
  0.01 on 2000 z-scored genes gives exp(-40) for every pair and an identity kernel)
  -> branch 1: all 40 components            -> 7 classifiers
  -> branch 2: Flower Pollination Optimisation (FPO) selects a component subset
               (fitness = inner 5-fold CV accuracy)  -> 7 classifiers
Evaluation: stratified 10-fold cross-validation; accuracy, F1, MCC, Kappa.
Usage: python kpca_pipeline.py [--folds 10] [--seed 7]
"""
import argparse, json, os, numpy as np
from math import gamma, sin, pi
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, cohen_kappa_score
from sklearn.base import BaseEstimator, ClassifierMixin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class GMMClassifier(BaseEstimator, ClassifierMixin):
    """One Gaussian mixture per class; predict by highest log-likelihood + log prior."""
    def __init__(self, n_components=1, seed=0):
        self.n_components, self.seed = n_components, seed

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.m_ = [GaussianMixture(self.n_components, covariance_type="diag", reg_covar=1e-3,
                                   random_state=self.seed).fit(X[y == c]) for c in self.classes_]
        self.lp_ = [np.log(np.mean(y == c)) for c in self.classes_]
        return self

    def predict(self, X):
        s = np.column_stack([m.score_samples(X) + p for m, p in zip(self.m_, self.lp_)])
        return self.classes_[s.argmax(1)]


def classifiers(seed):
    return {
        "LDC": LDA(),
        "BLDC": LDA(solver="lsqr", shrinkage="auto"),      # Bayesian (shrinkage) linear discriminant
        "GMM": GMMClassifier(1, seed),
        "NBC": GaussianNB(),
        "DT": DecisionTreeClassifier(random_state=seed),
        "RF": RandomForestClassifier(200, random_state=seed),
        "SVM(RBF)": SVC(kernel="rbf", C=10, gamma="scale"),
    }


def levy(d, rng, beta=1.5):
    s = (gamma(1 + beta) * sin(pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    return 0.01 * rng.normal(0, s, d) / np.abs(rng.normal(0, 1, d)) ** (1 / beta)


def fpo_select(X, y, seed, n=20, iters=30, p_switch=0.8):
    """Flower Pollination Optimisation over a continuous [0,1]^d vector; feature j kept if > 0.5."""
    rng = np.random.default_rng(seed); d = X.shape[1]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    def fit(v):
        m = v > 0.5
        if m.sum() < 2: return 0.0
        return cross_val_score(GaussianNB(), X[:, m], y, cv=cv).mean() - 0.002 * m.sum() / d
    P = rng.random((n, d)); f = np.array([fit(p) for p in P]); g = P[f.argmax()].copy()
    for _ in range(iters):
        for i in range(n):
            if rng.random() < p_switch:                               # global pollination (Levy flight)
                c = P[i] + levy(d, rng) * 100 * (g - P[i])
            else:                                                     # local pollination
                a, b = rng.choice(n, 2, replace=False); c = P[i] + rng.random() * (P[a] - P[b])
            c = np.clip(c, 0, 1); fc = fit(c)
            if fc > f[i]: P[i], f[i] = c, fc
        g = P[f.argmax()].copy()
    return g > 0.5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", type=int, default=10); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    raw = np.loadtxt(os.path.join(ROOT, "data", "colon_alon_62x2000.csv"), delimiter=",")
    X, y = np.log2(raw[:, :2000]), raw[:, -1].astype(int)
    X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)          # per-patient z-score (no fold leakage)
    cv = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed)
    names = list(classifiers(a.seed))
    pred = {b: {k: np.zeros_like(y) for k in names} for b in ("KPCA", "KPCA+FPO")}
    kept = []
    for k, (tr, te) in enumerate(cv.split(X, y)):
        S = X[tr]; d2 = ((S[:, None, :] - S[None, :, :]) ** 2).sum(-1)
        g = 0.01 * 100 / np.median(d2[np.triu_indices(len(S), 1)])
        kp = KernelPCA(40, kernel="rbf", gamma=g).fit(S)
        Ztr, Zte = kp.transform(X[tr]), kp.transform(X[te])
        z = StandardScaler().fit(Ztr); Ztr, Zte = z.transform(Ztr), z.transform(Zte)
        m = fpo_select(Ztr, y[tr], a.seed + k); kept.append(int(m.sum()))
        for nm, clf in classifiers(a.seed).items():
            pred["KPCA"][nm][te] = clf.fit(Ztr, y[tr]).predict(Zte)
        for nm, clf in classifiers(a.seed).items():
            pred["KPCA+FPO"][nm][te] = clf.fit(Ztr[:, m], y[tr]).predict(Zte[:, m])
        print(f"fold {k + 1}/{a.folds}: FPO kept {m.sum()} of 40 components")
    res = {}
    print(f"\n{'Classifier':<10} {'Branch':<9} {'Acc %':>7} {'F1 %':>7} {'MCC':>7} {'Kappa':>7}")
    for b in pred:
        for nm in names:
            p = pred[b][nm]
            r = dict(acc=100 * accuracy_score(y, p), f1=100 * f1_score(y, p), mcc=matthews_corrcoef(y, p), kappa=cohen_kappa_score(y, p))
            res[f"{b}/{nm}"] = r
            print(f"{nm:<10} {b:<9} {r['acc']:7.2f} {r['f1']:7.2f} {r['mcc']:7.3f} {r['kappa']:7.3f}")
    res["fpo_components_kept_per_fold"] = kept
    out = os.path.join(ROOT, "results", "kpca_results.json"); json.dump(res, open(out, "w"), indent=1)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
