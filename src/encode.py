
from pathlib import Path
import numpy as np


def parse_optdigits_orig_windep(filepath: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse optdigits-orig.windep (decompressed .Z file) into (X, y) coordinates where "X" has shape (N, 1024) and "y" has shape (N). 
    """
    raw_lines = [line.strip() for line in filepath.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]

    features: list[list[int]] = []
    labels: list[int] = []

    i = 0
    while i < len(raw_lines):
        if len(raw_lines[i]) == 32 and set(raw_lines[i]).issubset({"0", "1"}):
            bitmap_rows = raw_lines[i : i + 32]
            if len(bitmap_rows) < 32 or not all(len(r) == 32 and set(r).issubset({"0", "1"}) for r in bitmap_rows):
                raise ValueError(f"Incomplete 32x32 bitmap starting near line {i + 1}")

            vec = [int(ch) for row in bitmap_rows for ch in row]
            i += 32

            if i >= len(raw_lines):
                raise ValueError("Missing label after final 32x32 bitmap")

            label_token = raw_lines[i].split()[0]
            label = int(label_token)
            if not (0 <= label <= 9):
                raise ValueError(f"Unexpected label {label} at line {i + 1}")

            features.append(vec)
            labels.append(label)
            i += 1

        else:
            i += 1

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype = np.int64)
    return X, y

def to_one_hot(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """
    Convert integer labels (N,) into one-hot targets (N, 10)
    """
    one_hot = np.zeros((y.shape[0], num_classes), dtype = np.float32)
    one_hot[np.arange(y.shape[0]), y] = 1.0
    return one_hot

def main() -> None:
    raw_path = Path("data/raw/optdigits-orig.windep")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents = True, exist_ok = True)

    X, y = parse_optdigits_orig_windep(raw_path)
    targets = to_one_hot(y, num_classes=10)

    print(f"Parsed instances: {X.shape[0]}")
    print(f"Input shape: {X.shape}")
    print(f"Targets shape: {targets.shape}")
    print(f"Class counts: {np.bincount(y, minlength=10).tolist()}")

    np.save(out_dir / "inputs.npy", X)
    np.save(out_dir / "targets.npy", targets)
    np.save(out_dir / "labels.npy", y)

    np.savetxt(out_dir / "inputs.csv", X, fmt="%d", delimiter=",")
    np.savetxt(out_dir / "targets.csv", targets, fmt="%d", delimiter=",")


if __name__ == "__main__":
    main()