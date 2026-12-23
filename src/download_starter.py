"""Fetch the original CC BY 4.0 arrays for tests and retraining."""
import hashlib
from urllib.request import urlopen
from .core import DATA

BASE = "https://huggingface.co/datasets/Siruyy/asl-static-landmarks-v1/resolve/main/"
EXPECTED = {
    "mean.npy": "8393adc560d0be7b910b430614dfb13abf1fa32bb6603b1aa7aeb44e4f91ff46",
    "std.npy": "33f6302ee363d971085ca05d5aa41b163a00ad12c0b1e1dfe2fb511adeb0858f",
    "X_test.npy": "256a21dfc7935501a8042b19b5b708c41f14c6d5335b26efbdef23298fa6ca0b",
    "X_train.npy": "764468119867c9af3d483c3f5c445e4c7f6b7aa8c1c08c338152847e49150bd2",
    "y_test.npy": "5a7c641d79f0cfe4f05152c6b3a2712decbe77ecc7750d9469e929589530cf00",
    "y_train.npy": "1c42e9f29003e8c8ad58f6ac1dca8b9529826e9fabfc482571238ab9d21dbf80",
}


def download():
    DATA.mkdir(exist_ok=True)
    for name, digest in EXPECTED.items():
        path = DATA / name
        if path.exists():
            content = path.read_bytes()
        else:
            with urlopen(BASE + name, timeout=60) as response:
                content = response.read()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}. Check the source before continuing.")
        if not path.exists():
            path.write_bytes(content)


if __name__ == "__main__":
    download()
