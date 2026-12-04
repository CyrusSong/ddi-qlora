"""Prepare the experiment splits from the DDI 2013 BRAT release."""
import argparse
import random
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "DDICorpusBrat"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "ddi"
MODEL_NAME = "Qwen/Qwen3-0.6B"
LABEL_LIST = ["mechanism", "effect", "advise", "int", "none"]
SEED = 42


def build_prompt(sentence, drug1, drug2):
    return (
        f'下面是一段生物医学文献中的句子：\n\n"{sentence}"\n\n'
        f"请判断药物「{drug1}」和「{drug2}」之间的相互作用类型。\n"
        "可选类型：mechanism（药理机制）、effect（药效影响）、advise（用药建议）、"
        "int（一般相互作用）、none（无相互作用）\n\n"
        "请只回答类型名称。"
    )


def parse_annotations(path):
    entities, relations = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if line.startswith("T") and len(parts) >= 3:
            _, offsets = parts[1].split(" ", 1)
            spans = [tuple(map(int, part.split())) for part in offsets.split(";")]
            entities[parts[0]] = (parts[2], spans[0][0], spans[-1][1])
        elif line.startswith("R") and len(parts) >= 2:
            label, arg1, arg2 = parts[1].split()
            relations.append((label.lower(), arg1.split(":")[-1], arg2.split(":")[-1]))
    return entities, relations


def split_sentences(text):
    # Keep the historical sentence boundaries, including the full-document fallback.
    sentences = []
    for line in re.finditer(r"[^\n]+", text):
        for match in re.finditer(r"[^.]*\.(?:\s|$)|[^.]+$", line.group()):
            sentence = match.group().rstrip()
            if sentence:
                start = line.start() + match.start()
                sentences.append((sentence, start, start + len(sentence)))
    return sentences or [(text.strip(), 0, len(text))]


def shared_sentence(sentences, first, second):
    for sentence, start, end in sentences:
        if start <= min(first[1], second[1]) and max(first[2], second[2]) <= end:
            return sentence
    return None


def example(sentence, first, second, label):
    return {
        "user_prompt": build_prompt(sentence, first, second),
        "assistant_response": label,
        "sentence": sentence,
        "drug1": first,
        "drug2": second,
        "gold_label": label,
    }


def parse_split(directories):
    positives, negatives = [], []
    for directory in directories:
        # Sort by the original filename, also on case-insensitive filesystems.
        documents = sorted(directory.glob("*.txt"), key=lambda path: path.name)
        if not documents:
            raise FileNotFoundError(f"Expected BRAT .txt/.ann pairs under {directory}")
        for path in documents:
            text = path.read_text(encoding="utf-8")
            entities, relations = parse_annotations(path.with_suffix(".ann"))
            sentences = split_sentences(text)
            annotated = {frozenset((a, b)) for _, a, b in relations}
            seen = set()
            for label, a, b in relations:
                pair = frozenset((a, b))
                if label not in LABEL_LIST[:-1] or pair in seen or a not in entities or b not in entities:
                    continue
                seen.add(pair)
                first, second = entities[a], entities[b]
                sentence = shared_sentence(sentences, first, second) or text.strip()
                positives.append(example(sentence, first[0], second[0], label))
            for a, b in combinations(entities, 2):
                if frozenset((a, b)) in annotated:
                    continue
                first, second = entities[a], entities[b]
                sentence = shared_sentence(sentences, first, second)
                if sentence:
                    negatives.append(example(sentence, first[0], second[0], "none"))
    return positives, negatives


def sample_pairs(positives, negatives, rng):
    limit = 2 * len(positives)
    if len(negatives) > limit:
        rng.shuffle(negatives)
        negatives = negatives[:limit]
    combined = positives + negatives
    rng.shuffle(combined)
    return combined


def load_and_process_ddi(data_dir=DEFAULT_DATA_DIR):
    data_dir = Path(data_dir)
    train_dir, test_dir = data_dir / "Train", data_dir / "Test"
    if not (test_dir / "DrugBank").is_dir():
        test_dir = test_dir / "Test for DDI Extraction task"
    sources = ("DrugBank", "MedLine")
    train_pairs = parse_split([train_dir / source for source in sources])
    test_pairs = parse_split([test_dir / source for source in sources])
    rng = random.Random(SEED)
    # The original script samples test negatives first using the same generator.
    test = sample_pairs(*test_pairs, rng)
    train_dev = sample_pairs(*train_pairs, rng)
    indices = list(range(len(train_dev)))
    random.Random(SEED).shuffle(indices)
    val_indices = set(indices[:max(1, int(len(train_dev) * 0.1))])
    splits = {
        "train": [row for i, row in enumerate(train_dev) if i not in val_indices],
        "val": [row for i, row in enumerate(train_dev) if i in val_indices],
        "test": test,
    }
    for split, rows in splits.items():
        counts = Counter(row["gold_label"] for row in rows)
        if not rows:
            raise ValueError(f"Empty {split} split under {data_dir}")
        print(f"{split}: {len(rows)} examples {dict(sorted(counts.items()))}")
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    load_and_process_ddi(parser.parse_args().data_dir)
