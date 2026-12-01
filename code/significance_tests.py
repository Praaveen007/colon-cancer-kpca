"""Mann-Whitney U and Friedman tests on the classifier accuracies reported in the paper (Table VI)."""
from scipy.stats import mannwhitneyu, friedmanchisquare

# LDC, BLDC, GMM, NBC, DT, RF, SVM(RBF)
kpca = [72.58, 72.58, 80.65, 83.87, 82.26, 87.10, 85.48]
aao  = [83.87, 83.87, 83.87, 88.71, 85.48, 90.32, 90.32]
fpo  = [88.71, 88.71, 93.55, 95.16, 91.94, 96.77, 95.16]

for name, a, b in (("AAO vs FPO", aao, fpo), ("KPCA vs FPO", kpca, fpo), ("KPCA vs AAO", kpca, aao)):
    s, p = mannwhitneyu(a, b, alternative="less")
    print(f"Mann-Whitney U ({name}): U = {s:.1f}, p = {p:.4f}")
s, p = friedmanchisquare(kpca, aao, fpo)
print(f"Friedman (KPCA, AAO, FPO): chi2 = {s:.4f}, p = {p:.4f}")
