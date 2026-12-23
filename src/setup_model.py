"""Install the packaged model without overwriting local training."""
from shutil import copyfile
from .core import DATA, MODEL, ROOT


def setup():
    DATA.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    if not MODEL.exists():
        copyfile(ROOT / "pretrained" / "signbridge.pkl", MODEL)


if __name__ == "__main__":
    setup()
