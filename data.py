from collections.abc import Iterable

import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from torch.utils.data import DataLoader, TensorDataset, random_split

DATASET = "BabyLM-community/BabyLM-2026-Strict-Small"
VOCAB_SIZE = 8000
MAX_SEQUENCE_LENGTH = 256
BATCH_SIZE = 32
VAL_SPLIT = 0.05
SEED = 42
IGNORE = -100


def load_texts(dataset_name: str = DATASET) -> list[str]:
    """Load non-null texts from the corpus's training split."""
    dataset = load_dataset(dataset_name, split="train")
    return [text for text in dataset["text"] if text is not None]


def train_tokenizer(texts: Iterable[str], vocab_size: int = VOCAB_SIZE) -> Tokenizer:
    """Train the byte-level BPE tokenizer used for pretraining."""
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def make_dataset(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    *,
    sequence_length: int = MAX_SEQUENCE_LENGTH,
) -> TensorDataset:
    """Pack texts into fixed-length chunks with next-token targets."""

    eos_id = tokenizer.token_to_id("<eos>")
    pad_id = tokenizer.token_to_id("<pad>")

    all_tokens = []
    for text in texts:
        all_tokens.extend(tokenizer.encode(text, add_special_tokens=False).ids)
        all_tokens.append(eos_id)

    chunks = []
    for start in range(0, len(all_tokens) - 1, sequence_length):
        # The extra token supplies the target for the last input position.
        chunk = all_tokens[start : start + sequence_length + 1]
        chunk += [pad_id] * (sequence_length + 1 - len(chunk))
        chunks.append(chunk)

    packed = torch.tensor(chunks, dtype=torch.long)
    inputs = packed[:, :-1]
    targets = packed[:, 1:].clone()
    targets[targets == pad_id] = IGNORE
    return TensorDataset(inputs, targets)


def make_dataloaders(
    dataset: TensorDataset,
    *,
    batch_size: int = BATCH_SIZE,
    val_split: float = VAL_SPLIT,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader]:
    """Split packed chunks reproducibly and shuffle only the training loader."""
    n_val = int(len(dataset) * val_split)

    train_set, val_set = random_split(
        dataset,
        [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
