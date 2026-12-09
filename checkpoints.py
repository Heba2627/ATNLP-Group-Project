import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from transformer import GPT2


def load_epoch(
    run_dir: str | Path, epoch: int, *, device: str | torch.device = "cpu"
) -> tuple[GPT2, Tokenizer]:
    """Load an epoch's model and the tokenizer saved with its run."""
    run_dir = Path(run_dir)
    with (run_dir / "config.json").open(encoding="utf-8") as f:
        config = json.load(f)["model"]

    state_dict = torch.load(
        run_dir / "checkpoints" / f"epoch_{epoch:02d}.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = GPT2(**config)
    model.load_state_dict(state_dict)
    model.to(device).eval()

    tokenizer = Tokenizer.from_file(str(run_dir / "tokenizer.json"))
    return model, tokenizer
