"""Move default reproduction outputs aside without deleting them."""

from datetime import datetime
from shutil import move

from loan_default.config import DEFAULT_SPLITS_DIR, DEFAULT_TRAIN_RUN, LOCAL_EDA_DIR, PROJECT_ROOT


def main():
    dest = PROJECT_ROOT / "archive" / "local" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for path in (DEFAULT_SPLITS_DIR, DEFAULT_TRAIN_RUN, LOCAL_EDA_DIR):
        if not path.exists():
            continue
        if not path.resolve().is_relative_to(PROJECT_ROOT) or path.is_symlink():
            raise ValueError(f"Refusing to move {path}")
        target = dest / path.relative_to(PROJECT_ROOT)
        if not target.resolve().is_relative_to(PROJECT_ROOT):
            raise ValueError(f"Archive target resolves outside the project: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        move(path, target)
        print(f"{path.relative_to(PROJECT_ROOT)} -> {target.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
