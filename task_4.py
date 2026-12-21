import argparse
import json
import math
import platform
import random
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from task_1 import publish_summary, output
from task_2 import require_binary, split_data

SEEDS = (42, 123, 2026)
WIDTHS = (128, 64)
DROPOUT = .2
LEARNING_RATE = .001
WEIGHT_DECAY = .0001


class FlowMLP(nn.Sequential):
    def __init__(self, features, widths=WIDTHS, dropout=DROPOUT):
        layers = []
        for width in widths:
            layers.extend([nn.Linear(features, width), nn.ReLU(), nn.Dropout(dropout)])
            features = width
        super().__init__(*layers, nn.Linear(features, 1))


def build(features, widths=WIDTHS, dropout=DROPOUT):
    return FlowMLP(features, widths, dropout)


class FlowBatches:
    def __init__(self, x, y):
        if not len(y) or len(x) != len(y):
            raise ValueError("A data loader requires matching, nonempty feature and label arrays.")
        self.x, self.y = x, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, indices):
        # An integer index list copies only the current batch from the read-only memmaps.
        return (torch.from_numpy(self.x[indices].astype(np.float32, copy=False)),
                torch.from_numpy(self.y[indices].astype(np.float32, copy=False)))


def loader(x, y, batch, shuffle=False, seed=42):
    flows = FlowBatches(x, y)
    sampler = (RandomSampler(flows, generator=torch.Generator().manual_seed(seed))
               if shuffle else SequentialSampler(flows))
    return DataLoader(flows, batch_size=None, sampler=BatchSampler(sampler, batch, drop_last=False))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def score_batches(model, batches, device, criterion=None):
    scores, total = [], 0.
    model.eval()
    with torch.inference_mode():
        for x, y in batches:
            logits = model(x.to(device)).flatten()
            if criterion is not None:
                loss = criterion(logits, y.to(device)).item()
                if not math.isfinite(loss):
                    raise FloatingPointError("Non-finite MLP validation loss.")
                total += loss * len(x)
            scores.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(scores), total / len(batches.dataset)


def infer(model, x, y, batch, device):
    batches = loader(x, y, batch)
    synchronize(device)
    start = perf_counter()
    scores, _ = score_batches(model, batches, device)
    synchronize(device)
    return scores, (perf_counter() - start) * 10_000 / len(y)


def fit(x, y, val, target, seed, args, device):
    require_binary(y, "MLP training")
    require_binary(target, "MLP validation")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    train = loader(x, y, args.batch_size, shuffle=True, seed=seed)
    validation = loader(val, target, args.batch_size)
    model = build(x.shape[1]).to(device)
    positives = int(y.sum())
    pos_weight = (len(y) - positives) / positives
    if not math.isfinite(pos_weight) or pos_weight <= 0:
        raise ValueError("Invalid MLP positive-class weight.")
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history, best, best_state, best_epoch = [], -1, None, 0
    synchronize(device)
    started = perf_counter()
    stop_reason = "epoch_limit"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for features, labels in train:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features.to(device)).flatten()
            loss = criterion(logits, labels.to(device))
            loss_value = loss.detach().item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite MLP training loss at seed {seed}, epoch {epoch}.")
            loss.backward()
            optimizer.step()
            total += loss_value * len(labels)
        scores, validation_loss = score_batches(model, validation, device, criterion)
        ap = float(average_precision_score(target, scores))
        print(f"Seed {seed}, epoch {epoch}: validation AP {ap:.6f}", flush=True)
        history.append(dict(seed=seed, epoch=epoch, training_loss=total / len(y),
                            validation_loss=validation_loss, validation_pr_auc=ap))
        if ap > best:
            best, best_epoch = ap, epoch
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            stop_reason = "validation_plateau"
            break
    synchronize(device)
    elapsed = perf_counter() - started
    model.load_state_dict(best_state)
    _, inference = infer(model, val, target, args.batch_size, device)
    stats = dict(seed=seed, best_epoch=best_epoch, stopping_epoch=len(history), stop_reason=stop_reason,
                 validation_pr_auc=best,
                 training_seconds=elapsed, inference_seconds_per_10000=inference, pos_weight=pos_weight,
                 validation_loss=history[best_epoch - 1]["validation_loss"],
                 model_parameters=sum(parameter.numel() for parameter in model.parameters()))
    return best_state, history, stats


def device_options(parser):
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")


def get_device(args):
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but PyTorch cannot access CUDA.")
    torch.set_num_threads(4)
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                        if args.device == "auto" else args.device)


def hardware_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def write_summary(out):
    results = pd.read_csv(out / "seed_results.csv").rename(columns={"best_epoch": "epoch"}).assign(record_type="best_seed")
    history = pd.read_csv(out / "training_history.csv").assign(record_type="epoch")
    aggregate = pd.read_csv(out / "seed_aggregate.csv", index_col=0).rename_axis("statistic").reset_index()
    aggregate = aggregate.rename(columns={"best_epoch": "epoch"}).assign(record_type="seed_aggregate")
    combined = pd.concat([results, history, aggregate], ignore_index=True)
    parameters = json.loads((out / "model_parameters.json").read_text(encoding="utf-8"))
    combined["architecture_parameters"] = parameters["parameters"]
    combined["hidden_layers"] = json.dumps(parameters["widths"])
    combined["dropout"] = parameters["dropout"]
    combined["device"] = parameters["device"]
    combined["hardware"] = parameters["hardware"]
    combined["epoch_cap"] = parameters["epochs"]
    combined["patience"] = parameters["patience"]
    timing = pd.DataFrame([dict(record_type="total_training_time",
                                training_seconds=results.training_seconds.sum())])
    publish_summary(4, pd.concat([combined, timing], ignore_index=True))


def main():
    parser = argparse.ArgumentParser()
    device_options(parser)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    if min(args.epochs, args.patience) <= 0:
        parser.error("epochs and patience must be positive")
    device = get_device(args)
    hardware = hardware_name(device)
    print(f"Training on {hardware} ({device}), PyTorch {torch.__version__}, "
          f"{torch.get_num_threads()} CPU threads", flush=True)
    x, y = split_data("train")
    val, target = split_data("validation")
    out = output(4)
    figures = out / "training_figures"
    figures.mkdir(exist_ok=True)
    histories, results = [], []
    hyperparameters = dict(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                           batch_size=args.batch_size, epochs=args.epochs, patience=args.patience)
    best = -1
    for seed in SEEDS:
        state, history, stats = fit(x, y, val, target, seed, args, device)
        histories.extend(history)
        results.append(stats)
        checkpoint = dict(state=state, features=x.shape[1], widths=WIDTHS, dropout=DROPOUT,
                          hyperparameters=hyperparameters, stats=stats)
        torch.save(checkpoint, out / f"mlp_seed_{seed}.pt")
        if stats["validation_pr_auc"] > best:
            best = stats["validation_pr_auc"]
            torch.save(checkpoint, out / "best_mlp.pt")
    history = pd.DataFrame(histories)
    history.to_csv(out / "training_history.csv", index=False)
    table = pd.DataFrame(results)
    table.to_csv(out / "seed_results.csv", index=False)
    table.drop(columns="seed").select_dtypes(include="number").agg(["mean", "std"]).to_csv(
        out / "seed_aggregate.csv")
    stopping = ", ".join(f"seed {row.seed} stopped at {row.stopping_epoch} "
                         f"({row.stop_reason.replace('_', ' ')}, best epoch {row.best_epoch})"
                         for row in table.itertuples())
    (out / "conclusions.md").write_text(
        f"Mean validation AP was {table.validation_pr_auc.mean():.6f} "
        f"(sample SD {table.validation_pr_auc.std():.6f}) across three seeds. "
        f"The selected checkpoint achieved {best:.6f} validation AP on {hardware} ({device}). "
        f"The limit was {args.epochs} epochs and patience was {args.patience}. {stopping}. "
        "Fit times include validation. Inference timings are synchronized on CUDA and measured "
        "on the restored checkpoint, per 10,000 validation flows. "
        "Random seeds are set for Python, NumPy and PyTorch. CUDA seeds are reset, "
        "cuDNN deterministic mode is enabled, and cuDNN benchmarking is disabled. "
        "Cross-device bitwise reproducibility is unverified.\n\n"
        "### Answers to Task 4 questions\n\n"
        f"1. pos_weight = training benign / training attack = {table.pos_weight.iloc[0]:.6f}. "
        "It scales the positive term in the logit-space BCE objective and increases the penalty for missed attacks.\n"
        "2. Choosing epochs consumes labels. Early stopping uses validation AP and restores that "
        "checkpoint while reserving test for final estimation.\n"
        f"3. Validation AP ranges from {table.validation_pr_auc.min():.6f} to "
        f"{table.validation_pr_auc.max():.6f}, with sample SD {table.validation_pr_auc.std():.6f}. "
        "Small model differences should be read in light of that seed variation.\n\n"
        f"Total fit time across seeds was {table.training_seconds.sum():.1f} seconds. "
        f"Mean inference time was {table.inference_seconds_per_10000.mean():.5f} seconds per 10,000 flows.\n",
        encoding="utf-8")
    (out / "model_parameters.json").write_text(json.dumps(dict(
        parameters=sum(v.numel() for v in build(x.shape[1]).parameters()), widths=WIDTHS,
        dropout=DROPOUT, device=str(device), hardware=hardware, cpu_threads=torch.get_num_threads(),
        pytorch_version=str(torch.__version__), operating_system=platform.platform(),
        seeds=SEEDS, **hyperparameters
    ), indent=2), encoding="utf-8")
    for metric in ["training_loss", "validation_loss", "validation_pr_auc"]:
        ax = history.pivot(index="epoch", columns="seed", values=metric).plot(ylabel=metric)
        ax.figure.tight_layout()
        ax.figure.savefig(figures / f"{metric}.png")
        plt.close(ax.figure)
    write_summary(out)


if __name__ == "__main__":
    main()
