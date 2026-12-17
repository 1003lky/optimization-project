"""Fetch MNIST and the official Inception network used by pytorch-fid."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
MNIST_BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
FID_URL = (
    "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/"
    "pt_inception-2015-12-05-6726825d.pth"
)
FID_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def checksum(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, dest, algorithm, expected):
    if dest.is_file() and checksum(dest, algorithm) == expected:
        print("Already verified", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(url, timeout=120) as response, partial.open("wb") as f:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                f.write(block)
        if checksum(partial, algorithm) != expected:
            raise ValueError(f"Checksum mismatch for {dest.name}")
        partial.replace(dest)
        print("Downloaded and verified", dest.name)
    finally:
        partial.unlink(missing_ok=True)


def prepare():
    for filename, digest in MNIST_MD5.items():
        fetch(MNIST_BASE + filename, ROOT / "data" / filename, "md5", digest)
    fetch(FID_URL, ROOT / "fid_weights" / FID_URL.split("/")[-1], "sha256", FID_SHA256)


if __name__ == "__main__":
    prepare()
