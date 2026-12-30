"""Fetch the four original Fashion-MNIST archives and verify their checksums."""

from hashlib import md5
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen


SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
PROJECT = Path(__file__).resolve().parents[1] / "10_fashion_mnist"
DATA_DIR = PROJECT / "data" / "FashionMNIST" / "raw"
ARCHIVES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def checksum(path: Path) -> str:
    digest = md5(usedforsecurity=False)
    with path.open("rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, expected_checksum: str) -> None:
    destination = DATA_DIR / name
    if destination.is_file() and checksum(destination) == expected_checksum:
        print(f"Verified {name}")
        return

    # Replace the destination only after the full archive is verified.
    print(f"Downloading {name}", flush=True)
    with TemporaryDirectory(dir=DATA_DIR) as folder:
        temporary = Path(folder) / name
        with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
            with temporary.open("wb") as output:
                copyfileobj(response, output)
        if checksum(temporary) != expected_checksum:
            raise ValueError(f"Unexpected checksum for {name}")
        temporary.replace(destination)
    print(f"Verified {name}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected_checksum in ARCHIVES.items():
        download(name, expected_checksum)


if __name__ == "__main__":
    main()
