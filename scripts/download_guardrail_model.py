"""Download the guardrail's DeBERTa ONNX model (~740 MB) into a folder you choose.

    uv run --project api python scripts/download_guardrail_model.py E:\\saferoute-models

Then set GUARDRAIL_MODEL_DIR (uvicorn) or GUARDRAIL_MODEL_HOST_DIR (Docker Compose) to it.
"""

import sys

from huggingface_hub import hf_hub_download

REPO = "protectai/deberta-v3-base-prompt-injection-v2"

if len(sys.argv) != 2:
    sys.exit(__doc__)
for name in ("onnx/model.onnx", "onnx/tokenizer.json", "onnx/config.json"):
    print("downloaded", hf_hub_download(REPO, name, cache_dir=sys.argv[1]))
