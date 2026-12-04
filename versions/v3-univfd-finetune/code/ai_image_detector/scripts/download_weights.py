"""Download the official UnivFD head and pre-fetch the CLIP ViT-L/14 backbone.

    python -m ai_image_detector.scripts.download_weights

* ``fc_weights.pth`` (4 KB) from the UnivFD GitHub repository (MIT licence),
  verified by SHA-256.
* ``openai/clip-vit-large-patch14`` from the Hugging Face Hub (~1.7 GB, cached
  in ``~/.cache/huggingface``), the converted OpenAI CLIP checkpoint.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from ..models.univfd import OFFICIAL_HEAD_SHA256, OFFICIAL_HEAD_URL
from ..utils.common import load_config, sha256_file


def download_head(destination: Path) -> None:
    if destination.is_file() and sha256_file(destination) == OFFICIAL_HEAD_SHA256:
        print(f"UnivFD head already present: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".part")
    print(f"Downloading {OFFICIAL_HEAD_URL}")
    urllib.request.urlretrieve(OFFICIAL_HEAD_URL, tmp)
    digest = sha256_file(tmp)
    if digest != OFFICIAL_HEAD_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for UnivFD head: {digest} != {OFFICIAL_HEAD_SHA256}")
    tmp.replace(destination)
    print(f"Saved {destination} (sha256 verified)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="ai_image_detector/configs/config.yaml")
    parser.add_argument("--skip-clip", action="store_true", help="only fetch the 4 KB head")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    download_head(Path(cfg["model"]["head_weights"]))
    if not args.skip_clip:
        from transformers import CLIPVisionModelWithProjection

        name = cfg["model"]["clip_name"]
        print(f"Fetching {name} from the Hugging Face Hub (cached after the first run)")
        CLIPVisionModelWithProjection.from_pretrained(name)
        print("CLIP backbone ready")


if __name__ == "__main__":
    main()
