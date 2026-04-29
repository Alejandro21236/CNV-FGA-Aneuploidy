#!/usr/bin/env python3
import os, glob, random
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, precision_recall_curve
)

import matplotlib.pyplot as plt

# =========================
# CONFIG (unchanged)
# =========================

EMBED_ROOT = "/fs/scratch/PAS2942/Users/AbdulRehman/ResearchProjects/genemutations/datasets"
LABEL_CSV = "/fs/scratch/PAS2942/Alejandro/datasets/PANCNV/mrnuts2.csv"

PROJECT_DIRS = {
    "TCGA-BRCA": "brca_dataset",
    "TCGA-STAD": "stad_dataset",
    "TCGA-KIRC": "kixx_dataset",
    "TCGA-LIHC": "lihc_dataset",
    "TCGA-LUAD": "luad_dataset",
    "TCGA-LUSC": "lusc_dataset",
    "TCGA-PAAD": "paad_dataset",
}

TEST_PROJECT = "TCGA-KIRC"

DEVICE = "cuda"
EPOCHS = 20
LR = 1e-4
BATCH_SIZE = 1

# memory caps
MAX_PATCHES = 2048
MAX_CELLS_PER_PATCH = 16

TASKS = ["fga_total", "cin_score", "aneuploidy_fraction"]

# NOTE: original hard-coded THRESHOLDS are intentionally left here but no longer used
# for label binarization; labels are now created via cohort-specific median thresholds.
THRESHOLDS = {
    "fga_total": 0.45201129831348524,
    "cin_score": 0.45201129831348524,
    "aneuploidy_fraction": 0.6818181818181818,
}

OUTDIR = "cnvmodel_outputs_median50"
N_CAL_BINS = 10

# =========================
# UTILITIES
# =========================

def case_id_from_fname(fname):
    return "-".join(os.path.basename(fname).split("-")[:3])

def compute_metrics(y_true, y_prob, thr=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "AUC": roc_auc_score(y_true, y_prob),
        "AUPRC": average_precision_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "BACC": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Sensitivity": tp / (tp + fn + 1e-8),
        "Specificity": tn / (tn + fp + 1e-8),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
def compute_metrics_at_threshold(y_true, y_prob, thr: float):
    out = compute_metrics(y_true, y_prob, thr=thr)
    out["Threshold"] = float(thr)
    out["YoudenJ"] = out["Sensitivity"] + out["Specificity"] - 1.0
    return out

def youden_threshold(y_true, y_prob):
    # Youden J maximizes TPR - FPR
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(thr[k]), float(j[k])

def brier_score(y_true, y_prob):
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    return float(np.mean((y_prob - y_true) ** 2))

def calibration_points(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(y_prob, bins) - 1
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        mask = (idx == b)
        if mask.sum() == 0:
            continue
        xs.append(float(y_prob[mask].mean()))
        ys.append(float(y_true[mask].mean()))
        ns.append(int(mask.sum()))
    return xs, ys, ns

def save_calibration_plot(cohort, task, y_true, y_prob, outdir, tag):
    xs, ys, ns = calibration_points(y_true, y_prob, n_bins=N_CAL_BINS)

    plt.figure()
    # identity line
    plt.plot([0, 1], [0, 1])
    if len(xs) > 0:
        plt.plot(xs, ys, marker='o')
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraction positive")
    plt.title(f"{cohort} | {task} | calibration ({tag}) | Brier={brier_score(y_true, y_prob):.4f}")
    plt.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    fn = os.path.join(outdir, f"{cohort}__{task}__calibration__{tag}.png")
    plt.savefig(fn, dpi=200)
    plt.close()
    
def save_roc_plot(cohort, task, y_true, y_prob, outdir, tag):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{cohort} | {task} | ROC ({tag})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{cohort}__{task}__roc__{tag}.png"), dpi=200)
    plt.close()


def save_pr_plot(cohort, task, y_true, y_prob, outdir, tag):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)

    plt.figure()
    plt.plot(rec, prec, label=f"AUPRC={auprc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{cohort} | {task} | PR ({tag})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{cohort}__{task}__pr__{tag}.png"), dpi=200)
    plt.close()


def bootstrap_ci_auc_auprc(y_true, y_prob, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    aucs, auprcs = [], []

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    n = len(y_true)

    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        yb = y_true[idx]
        pb = y_prob[idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(roc_auc_score(yb, pb))
        auprcs.append(average_precision_score(yb, pb))

    return {
        "AUC_CI_low": float(np.percentile(aucs, 2.5)),
        "AUC_CI_high": float(np.percentile(aucs, 97.5)),
        "AUPRC_CI_low": float(np.percentile(auprcs, 2.5)),
        "AUPRC_CI_high": float(np.percentile(auprcs, 97.5)),
    }


def decision_curve(y_true, y_prob, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.01, 0.81, 0.01)

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    n = len(y_true)
    prevalence = y_true.mean()

    rows = []
    for pt in thresholds:
        pred = (y_prob >= pt).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        nb_model = (tp / n) - (fp / n) * (pt / (1 - pt))
        nb_all = prevalence - (1 - prevalence) * (pt / (1 - pt))
        rows.append({
            "threshold": float(pt),
            "net_benefit_model": float(nb_model),
            "net_benefit_all": float(nb_all),
            "net_benefit_none": 0.0,
        })
    return pd.DataFrame(rows)


def save_decision_curve_plot(cohort, task, y_true, y_prob, outdir, tag):
    df = decision_curve(y_true, y_prob)

    plt.figure()
    plt.plot(df["threshold"], df["net_benefit_model"], label="Model")
    plt.plot(df["threshold"], df["net_benefit_all"], label="Treat all")
    plt.plot(df["threshold"], df["net_benefit_none"], label="Treat none")
    plt.xlabel("Threshold probability")
    plt.ylabel("Net benefit")
    plt.title(f"{cohort} | {task} | DCA ({tag})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{cohort}__{task}__dca__{tag}.png"), dpi=200)
    plt.close()

    df.to_csv(os.path.join(outdir, f"{cohort}__{task}__dca__{tag}.csv"), index=False)

def has_any_cells(npy_path):
    try:
        slide = np.load(npy_path, allow_pickle=True).item()
    except Exception:
        return False
    for v in slide.values():
        if "cell_embeddings" in v and len(v["cell_embeddings"]) > 0:
            return True
    return False

# =========================
# DATASET
# =========================

class SlideDataset(Dataset):
    def __init__(self, files, label_map):
        self.files = files
        self.label_map = label_map

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f = self.files[idx]
        slide = np.load(f, allow_pickle=True).item()

        keys = list(slide.keys())
        if len(keys) > MAX_PATCHES:
            keys = random.sample(keys, MAX_PATCHES)

        patch_tokens, cell_tokens, cell_types, coords = [], [], [], []

        for (x, y) in keys:
            v = slide[(x, y)]
            patch_tokens.append(v["patch_embeddings"])
            coords.append([x, y])

            cells = list(zip(v["cell_embeddings"], v["cell_types"]))
            if len(cells) > MAX_CELLS_PER_PATCH:
                cells = random.sample(cells, MAX_CELLS_PER_PATCH)

            for emb, ctype in cells:
                cell_tokens.append(emb)
                cell_types.append(ctype)

        patch_tokens = torch.from_numpy(np.stack(patch_tokens, axis=0)).float()

        if len(cell_tokens) > 0:
            cell_tokens = torch.from_numpy(np.stack(cell_tokens, axis=0)).float()
        else:
            cell_tokens = torch.empty((0, 0), dtype=torch.float32)

        cell_types = torch.tensor(cell_types, dtype=torch.long)
        coords = torch.tensor(coords, dtype=torch.float32)

        y = self.label_map[f]
        case_id = case_id_from_fname(f)
        return patch_tokens, cell_tokens, cell_types, coords, y, case_id

# =========================
# LOAD LABELS
# =========================

labels_df = pd.read_csv(LABEL_CSV).set_index("Case ID")

print("LABEL_CSV:", LABEL_CSV)
print("labels_df rows:", len(labels_df))
print("labels_df index example:", labels_df.index[:5].tolist())

# =========================
# MODEL (unchanged)
# =========================

# ===== DROP-IN REPLACEMENT BLOCK =====
# Replace: MultiTaskPrecomputed, AttentionPool globals, pool_tokens_to_embedding, AND run_one_cohort
# Keep: your DEVICE="cuda", skipping rules, binarize_row, everything after WITHIN-COHORT TEST unchanged.

class AttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, 1)

    def forward(self, x):
        # x: [B, N, D] -> [B, D]
        scores = self.attn(x)                  # [B, N, 1]
        weights = torch.softmax(scores, dim=1) # [B, N, 1]
        return (weights * x).sum(dim=1)        # [B, D]


class MultiTaskPrecomputed(nn.Module):
    """
    Trainable attention pooling INSIDE the model (no globals).
    Keeps your skipping rules exactly.
    """
    def __init__(self, patch_dim: int, cell_dim: int, n_tasks: int, dropout: float = 0.0):
        super().__init__()
        self.patch_pool = AttentionPool(patch_dim)
        self.cell_pool  = AttentionPool(cell_dim)
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(patch_dim + cell_dim, n_tasks),
        )

    def pool_tokens_to_embedding(self, patch, cell, expected_cell_dim: int):
        # Patch pooling (ATTENTION) - same behavior as before
        if patch.dim() == 3:
            z_patch = self.patch_pool(patch)
        else:
            z_patch = patch

        # RULE 1: no cell tokens => skip sample entirely (UNCHANGED)
        if cell.numel() == 0:
            return None

        # Cell pooling (ATTENTION) - same behavior as before
        if cell.dim() == 3:
            z_cell = self.cell_pool(cell)
        else:
            z_cell = cell

        Dc = int(z_cell.shape[-1])

        # RULE 2: dim lower than expected => skip sample entirely (UNCHANGED)
        if Dc < expected_cell_dim:
            return None

        # Truncate if higher than expected (UNCHANGED)
        if Dc > expected_cell_dim:
            z_cell = z_cell[:, :expected_cell_dim]

        # Final concatenation (UNCHANGED)
        return torch.cat([z_patch, z_cell], dim=-1)

    def forward(self, patch, cell, expected_cell_dim: int):
        z = self.pool_tokens_to_embedding(patch, cell, expected_cell_dim)
        if z is None:
            return None
        return self.net(z)


def run_one_cohort(cohort_name: str, files: list):
    print("\n=========================")
    print("COHORT:", cohort_name)
    print("files:", len(files))
    print("=========================")

    if len(files) < 10:
        print("Skipping cohort (too few files).")
        return

    from collections import defaultdict

    case_to_files = defaultdict(list)
    for f in files:
        cid = case_id_from_fname(f)
        if cid in labels_df.index:
            case_to_files[cid].append(f)

    unique_cases = sorted(case_to_files.keys())

    if len(unique_cases) < 10:
        print("Skipping cohort (too few unique labeled cases).")
        return

    strat_task = "fga_total"
    case_vals = np.array([float(labels_df.loc[cid, strat_task]) for cid in unique_cases], dtype=float)
    global_thr = float(np.nanmedian(case_vals))
    y_cases = np.array([int(float(labels_df.loc[cid, strat_task]) >= global_thr) for cid in unique_cases], dtype=int)

    if len(np.unique(y_cases)) < 2:
        print("Skipping cohort (only one class after stratification).")
        return

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_rows = []

    cohort_outdir = os.path.join(OUTDIR, cohort_name)
    os.makedirs(cohort_outdir, exist_ok=True)

    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(unique_cases, y_cases), 1):
        print(f"\n==================== FOLD {fold_idx}/5 ====================")

        trainval_cases = [unique_cases[i] for i in trainval_idx]
        test_cases = [unique_cases[i] for i in test_idx]

        y_trainval = np.array(
            [int(float(labels_df.loc[cid, strat_task]) >= global_thr) for cid in trainval_cases],
            dtype=int
        )

        train_cases, val_cases = train_test_split(
            trainval_cases,
            test_size=0.15,
            random_state=42,
            stratify=y_trainval
        )

        train_files = [f for c in train_cases for f in case_to_files[c]]
        val_files   = [f for c in val_cases   for f in case_to_files[c]]
        test_files  = [f for c in test_cases  for f in case_to_files[c]]

        if len(train_files) == 0 or len(val_files) == 0 or len(test_files) == 0:
            print("Skipping fold due to empty split.")
            continue

        train_cids = [case_id_from_fname(f) for f in train_files if case_id_from_fname(f) in labels_df.index]

        med_thr = {}
        for t in TASKS:
            vals = np.array([float(labels_df.loc[cid, t]) for cid in train_cids], dtype=float)
            med_thr[t] = float(np.nanmedian(vals))

        print("Median thresholds (train-only):", med_thr)

        def binarize_row(row):
            return torch.tensor(
                [int(float(row[t]) >= med_thr[t]) for t in TASKS],
                dtype=torch.float32
            )

        train_label_map, val_label_map, test_label_map = {}, {}, {}
        for f in train_files:
            train_label_map[f] = binarize_row(labels_df.loc[case_id_from_fname(f)])
        for f in val_files:
            val_label_map[f] = binarize_row(labels_df.loc[case_id_from_fname(f)])
        for f in test_files:
            test_label_map[f] = binarize_row(labels_df.loc[case_id_from_fname(f)])

        train_loader = DataLoader(SlideDataset(train_files, train_label_map), batch_size=BATCH_SIZE, shuffle=True)
        val_loader   = DataLoader(SlideDataset(val_files, val_label_map), batch_size=BATCH_SIZE, shuffle=False)
        test_loader  = DataLoader(SlideDataset(test_files, test_label_map), batch_size=BATCH_SIZE, shuffle=False)

        expected_cell_dim = None
        patch_dim = None
        for batch in train_loader:
            patch, cell, ctype, coords, y0, case_id = batch
            if cell.numel() > 0 and int(cell.shape[-1]) > 0:
                expected_cell_dim = int(cell.shape[-1])
                patch_dim = int(patch.shape[-1])
                break

        if expected_cell_dim is None or patch_dim is None:
            raise RuntimeError("Could not find any training sample with non-empty cell tokens.")

        model = MultiTaskPrecomputed(
            patch_dim=patch_dim,
            cell_dim=expected_cell_dim,
            n_tasks=len(TASKS),
            dropout=0.1
        ).to(DEVICE)

        pos_counts = torch.zeros(len(TASKS))
        neg_counts = torch.zeros(len(TASKS))
        for y in train_label_map.values():
            pos_counts += y
            neg_counts += (1 - y)

        pos_weight = (neg_counts / (pos_counts + 1e-8)).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

        def collect(loader):
            model.eval()
            results = {t: {"y": [], "p": [], "case_id": []} for t in TASKS}
            skipped = 0
            used = 0

            with torch.no_grad():
                for batch in loader:
                    patch, cell, ctype, coords, y, case_id = batch
                    patch = patch.to(DEVICE)
                    cell  = cell.to(DEVICE)
                    y     = y.to(DEVICE)

                    logits = model(patch, cell, expected_cell_dim)
                    if logits is None:
                        skipped += 1
                        continue

                    probs = torch.sigmoid(logits).cpu().numpy()
                    y_np = y.cpu().numpy()

                    batch_case_ids = [str(x) for x in case_id]

                    for b in range(probs.shape[0]):
                        for i, t in enumerate(TASKS):
                            results[t]["y"].append(float(y_np[b, i]))
                            results[t]["p"].append(float(probs[b, i]))
                            results[t]["case_id"].append(batch_case_ids[b])

                    used += probs.shape[0]

            return results, used, skipped

        best_val_auc = -1.0
        best_state = None

        for epoch in range(EPOCHS):
            model.train()
            last_loss = None
            skipped = 0
            used = 0

            for batch in tqdm(train_loader, leave=False, desc=f"{cohort_name} F{fold_idx} E{epoch+1}"):
                patch, cell, ctype, coords, y, case_id = batch
                patch = patch.to(DEVICE)
                cell  = cell.to(DEVICE)
                y     = y.to(DEVICE)

                logits = model(patch, cell, expected_cell_dim)
                if logits is None:
                    skipped += 1
                    continue

                loss = criterion(logits, y)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                last_loss = loss.item()
                used += 1

            if used == 0:
                raise RuntimeError("No valid training samples in this epoch.")

            val_res, val_used, val_skipped = collect(val_loader)
            if val_used == 0:
                raise RuntimeError("No valid validation samples in this fold.")

            val_auc_mean = float(np.mean([
                roc_auc_score(val_res[t]["y"], val_res[t]["p"])
                for t in TASKS
            ]))

            if val_auc_mean > best_val_auc:
                best_val_auc = val_auc_mean
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            print(
                f"[{cohort_name} | fold {fold_idx} | epoch {epoch+1}] "
                f"loss={last_loss:.4f} | valAUC={val_auc_mean:.4f} | "
                f"BEST={best_val_auc:.4f} | used={used} | skipped={skipped}"
            )

        if best_state is not None:
            model.load_state_dict(best_state)

        val_res, val_used, val_skipped = collect(val_loader)
        test_res, test_used, test_skipped = collect(test_loader)

        if test_used == 0:
            raise RuntimeError("No valid test samples.")

        print(f"VAL used={val_used} | skipped_batches={val_skipped}")
        print(f"TEST used={test_used} | skipped_batches={test_skipped}")

        fold_outdir = os.path.join(cohort_outdir, f"fold_{fold_idx}")
        os.makedirs(fold_outdir, exist_ok=True)

        for t in TASKS:
            yv = np.array(val_res[t]["y"], dtype=int)
            pv = np.array(val_res[t]["p"], dtype=float)
            yt = np.array(test_res[t]["y"], dtype=int)
            pt = np.array(test_res[t]["p"], dtype=float)

            m05 = compute_metrics(yt, pt, thr=0.5)
            thr, j = youden_threshold(yv, pv)
            my = compute_metrics_at_threshold(yt, pt, thr)

            save_calibration_plot(cohort_name, t, yt, pt, fold_outdir, tag=f"fold_{fold_idx}_test")
            save_roc_plot(cohort_name, t, yt, pt, fold_outdir, tag=f"fold_{fold_idx}_test")
            save_pr_plot(cohort_name, t, yt, pt, fold_outdir, tag=f"fold_{fold_idx}_test")
            save_decision_curve_plot(cohort_name, t, yt, pt, fold_outdir, tag=f"fold_{fold_idx}_test")

            df_pred = pd.DataFrame({
                "fold": fold_idx,
                "task": t,
                "case_id": test_res[t]["case_id"],
                "y_true": yt,
                "prob": pt,
                "pred_0.5": (pt >= 0.5).astype(int),
                "pred_youden": (pt >= thr).astype(int),
            })
            df_pred.to_csv(
                os.path.join(fold_outdir, f"{cohort_name}__{t}__fold_{fold_idx}__test_predictions.csv"),
                index=False
            )

            row = {
                "fold": fold_idx,
                "task": t,
                "val_threshold": thr,
                "val_youdenJ": j,
                **m05,
                "Threshold_youden": my["Threshold"],
                "AUC_youden": my["AUC"],
                "AUPRC_youden": my["AUPRC"],
                "Accuracy_youden": my["Accuracy"],
                "BACC_youden": my["BACC"],
                "Precision_youden": my["Precision"],
                "Recall_youden": my["Recall"],
                "F1_youden": my["F1"],
                "Sensitivity_youden": my["Sensitivity"],
                "Specificity_youden": my["Specificity"],
                "TN_youden": my["TN"],
                "FP_youden": my["FP"],
                "FN_youden": my["FN"],
                "TP_youden": my["TP"],
                "Brier": brier_score(yt, pt),
            }
            fold_rows.append(row)

            print(t)
            print("  test@0.5:", m05)
            print(f"  youden@val: thr={thr:.6f} | J={j:.6f}")
            print("  test@youden:", my)
            print(f"  Brier(test): {brier_score(yt, pt):.6f}")

    df_folds = pd.DataFrame(fold_rows)
    df_folds.to_csv(os.path.join(cohort_outdir, "cv5_fold_metrics.csv"), index=False)

    pred_files = glob.glob(os.path.join(cohort_outdir, "fold_*", f"{cohort_name}__*__fold_*__test_predictions.csv"))
    oof_dfs = [pd.read_csv(pf) for pf in pred_files]

    if len(oof_dfs) > 0:
        df_oof = pd.concat(oof_dfs, ignore_index=True)
        df_oof.to_csv(os.path.join(cohort_outdir, "cv5_oof_predictions.csv"), index=False)

        pooled_rows = []
        for t in TASKS:
            dft = df_oof[df_oof["task"] == t].copy()
            yt = dft["y_true"].values.astype(int)
            pt = dft["prob"].values.astype(float)

            pooled = compute_metrics(yt, pt, thr=0.5)
            ci = bootstrap_ci_auc_auprc(yt, pt, n_boot=1000, seed=42)

            save_roc_plot(cohort_name, t, yt, pt, cohort_outdir, tag="pooled_oof")
            save_pr_plot(cohort_name, t, yt, pt, cohort_outdir, tag="pooled_oof")
            save_calibration_plot(cohort_name, t, yt, pt, cohort_outdir, tag="pooled_oof")
            save_decision_curve_plot(cohort_name, t, yt, pt, cohort_outdir, tag="pooled_oof")

            pooled_rows.append({
                "task": t,
                **pooled,
                **ci,
                "Brier": brier_score(yt, pt),
            })

        pd.DataFrame(pooled_rows).to_csv(
            os.path.join(cohort_outdir, "cv5_pooled_oof_metrics.csv"),
            index=False
        )

    df_summary = (
        df_folds.groupby("task")[[
            "AUC", "AUPRC", "Accuracy", "BACC", "Precision", "Recall", "F1",
            "Sensitivity", "Specificity", "TN", "FP", "FN", "TP", "Brier",
            "AUC_youden", "AUPRC_youden", "Accuracy_youden", "BACC_youden",
            "Precision_youden", "Recall_youden", "F1_youden",
            "Sensitivity_youden", "Specificity_youden",
            "TN_youden", "FP_youden", "FN_youden", "TP_youden"
        ]]
        .agg(["mean", "std"])
    )
    df_summary.to_csv(os.path.join(cohort_outdir, "cv5_summary.csv"))

    print("\n========================= CV5 COMPLETE =========================")
    print(df_folds)
    print("\n=== Mean ± SD across folds ===")
    print(df_summary)

os.makedirs(OUTDIR, exist_ok=True)

cohort_files = {proj: [] for proj in PROJECT_DIRS.keys()}

for proj, d in PROJECT_DIRS.items():
    files = glob.glob(os.path.join(EMBED_ROOT, d, "*.npy"))
    print(proj, "dir:", os.path.join(EMBED_ROOT, d), "npy:", len(files))
    for f in files:
        cid = case_id_from_fname(f)
        if cid not in labels_df.index:
            continue
        if not has_any_cells(f):
            continue
        cohort_files[proj].append(f)

# =========================
# RUN ALL COHORTS (train/test within cohort)
# =========================

for proj in PROJECT_DIRS.keys():
    run_one_cohort(proj, cohort_files[proj])
