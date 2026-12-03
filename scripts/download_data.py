"""Download UCI Statlog German Credit original symbolic data (not numeric version)."""
from pathlib import Path
from urllib.request import urlopen

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
DEST = Path("data/raw/german.data")


def main() -> None:
    if DEST.exists():
        print(f"Dataset already exists: {DEST}")
        return
    print(f"Downloading from UCI: {URL}")
    try:
        with urlopen(URL, timeout=45) as response:
            contents = response.read()
    except Exception as exc:
        raise SystemExit(
            f"Download failed: {exc}\n"
            "Manually download german.data from the official UCI German Credit page "
            "and save it at data/raw/german.data."
        ) from exc
    lines = [line for line in contents.splitlines() if line.strip()]
    if len(lines) != 1000 or any(len(line.split()) != 21 for line in lines):
        raise ValueError("Unexpected downloaded data format; refusing to save")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_bytes(contents)
    print(f"Downloaded {len(lines)} records to {DEST}")


if __name__ == "__main__":
    main()
