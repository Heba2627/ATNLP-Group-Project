import torch
from tokenizers import Tokenizer
from datasets import load_dataset
from tokenizers.models import BPE
from collections.abc import Iterable
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from torch.utils.data import DataLoader, TensorDataset, random_split

DATASET = "BabyLM-community/BabyLM-2026-Strict-Small"
VOCAB_SIZE = 8000
MAX_SEQUENCE_LENGTH = 256
BATCH_SIZE = 32
VAL_SPLIT = 0.05
SEED = 42
IGNORE = -100


def load_texts(dataset_name: str = DATASET) -> list[str]:
    dataset = load_dataset(dataset_name, split="train")
    return [text for text in dataset["text"] if text is not None]


def split_texts(texts: list[str],
    *,
    val_split: float = VAL_SPLIT,
    seed: int = SEED,
) -> tuple[list[str], list[str]]:
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(texts), generator=generator).tolist()
    val_idx = set(perm[: int(len(texts) * val_split)])

    train_texts = [t for i, t in enumerate(texts) if i not in val_idx]
    val_texts = [t for i, t in enumerate(texts) if i in val_idx]
    return train_texts, val_texts


def train_tokenizer(texts: Iterable[str], vocab_size: int = VOCAB_SIZE) -> Tokenizer:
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
    train_set: TensorDataset,
    val_set: TensorDataset,
    *,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
