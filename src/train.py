
import csv
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from model import DigitPatternNet

def set_random_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a stratified train/val/test split and return arrays plus test indices
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)

        n_total = len(cls_indices)
        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))

        train_idx.extend(cls_indices[:n_train])
        val_idx.extend(cls_indices[n_train : n_train + n_val])
        test_idx.extend(cls_indices[n_train + n_val :])

    train_arr = np.array(train_idx)
    val_arr = np.array(val_idx)
    test_arr = np.array(test_idx)
    rng.shuffle(train_arr)
    rng.shuffle(val_arr)
    rng.shuffle(test_arr)

    return (
        X[train_arr],
        y[train_arr],
        X[val_arr],
        y[val_arr],
        X[test_arr],
        y[test_arr],
        test_arr
    )


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, X_tensor: torch.Tensor, y_tensor: torch.Tensor, device: torch.device) -> tuple[float, np.ndarray]:
    model.eval()
    logits = model(X_tensor.to(device))
    preds = torch.argmax(logits, dim=1)
    acc = (preds == y_tensor.to(device)).float().mean().item() * 100.0
    return acc, preds.cpu().numpy()



def train_single_config(
    hidden_dim: int,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    device: torch.device,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,    
) -> dict[str, float | int | np.ndarray]:
    model = DigitPatternNet(input_dim=X_train.shape[1], hidden_dim=hidden_dim, num_classes = 10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = lr, weight_decay = 1e-4)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size = batch_size, shuffle = True)
    best_val_acc = -1.0
    best_state = None

    for _epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        val_acc, _ = evaluate_accuracy(model, X_val, y_val, device)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    train_acc, _ = evaluate_accuracy(model, X_train, y_train, device)
    val_acc, _ = evaluate_accuracy(model, X_val, y_val, device)
    test_acc, test_preds = evaluate_accuracy(model, X_test, y_test, device)

    return {
        "hidden_nodes": hidden_dim,
        "train_acc": round(train_acc, 2),
        "val_acc": round(val_acc, 2),
        "test_acc": round(test_acc, 2),
        "test_preds": test_preds
    }


def main() -> None:
    set_random_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device type: {device}")

    data_dir = Path("data/processed")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    X = np.load(data_dir / "inputs.npy").astype(np.float32)
    y = np.load(data_dir / "labels.npy").astype(np.int64)

    X_tr, y_tr, X_va, y_va, X_te, y_te, test_indices = stratified_split(X, y)

    X_train = torch.from_numpy(X_tr)
    y_train = torch.from_numpy(y_tr)
    X_val = torch.from_numpy(X_va)
    y_val = torch.from_numpy(y_va)
    X_test = torch.from_numpy(X_te)
    y_test = torch.from_numpy(y_te)

    hidden_sizes = [10, 100, 500]
    results = []
    best_model_preds = None

    for h in hidden_sizes:
        res = train_single_config(h, X_train, y_train, X_val, y_val, X_test, y_test, device = device)
        results.append(res)
        best_model_preds = res["test_preds"]
        print(
            f"Hidden={h:3d} | Train Acc: {res['train_acc']:6.2f}% | "
            f"Val Acc: {res['val_acc']:6.2f}% | Test Acc: {res['test_acc']:6.2f}%"
        )

    metrics_path = out_dir / "metrics_summary.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["hidden_nodes", "train_acc", "val_acc", "test_acc"])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in ["hidden_nodes", "train_acc", "val_acc", "test_acc"]})


    sample_path = out_dir / "sample_predictions.csv"
    with sample_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset_index", "true_label", "predicted_label", "correct"])
        for idx, true_lbl, pred_lbl in zip(test_indices[:50], y_te[:50], best_model_preds[:50]):
            writer.writerow([int(idx), int(true_lbl), int(pred_lbl), int(true_lbl == pred_lbl)])

    print(f"\nSaved metrics to {metrics_path} and sample predictions to {sample_path}.")



if __name__ == "__main__":
    main()