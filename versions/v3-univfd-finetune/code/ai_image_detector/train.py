"""Entry point: ``python -m ai_image_detector.train --config ai_image_detector/configs/config.yaml``.

Also runnable as ``python ai_image_detector/train.py ...``. Run both from ``versions/v3-univfd-finetune/code``.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_image_detector.training.train import main  # noqa: E402

if __name__ == "__main__":
    main()
