from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


MODEL_REPO = (
    "johnBamma/"
    "icefall-asr-ksponspeech-pruned-transducer-stateless7-streaming-2024-06-12"
)
MODEL_REVISION = "8e2fd3a070828ef7facba3cbb5c7f6013112a32e"
FILES = {
    "exp/pretrained.pt": "pretrained.pt",
    "data/lang_bpe_5000/bpe.model": "bpe.model",
    "data/lang_bpe_5000/tokens.txt": "tokens.txt",
}
CHECKPOINT_SHA256 = "8c038290c1bbcb2351d8e1bb56a3635d0242c6c08c6b6dcd227262e6427c9301"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("models/pytorch/zipformer-ko"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    for remote_name, local_name in FILES.items():
        print(f"Downloading {MODEL_REPO}/{remote_name}")
        cached = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=remote_name,
            revision=MODEL_REVISION,
        )
        destination = args.output / local_name
        shutil.copy2(cached, destination)
        print(f"  -> {destination} ({destination.stat().st_size / 1024**2:.1f} MiB)")
        if local_name == "pretrained.pt":
            with destination.open("rb") as checkpoint_file:
                actual_sha256 = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
            if actual_sha256 != CHECKPOINT_SHA256:
                raise RuntimeError(
                    f"pretrained.pt SHA256 mismatch: {actual_sha256} != {CHECKPOINT_SHA256}"
                )
            print("  SHA256 verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
