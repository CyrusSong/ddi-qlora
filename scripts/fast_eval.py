"""Batch evaluation using the decoding and label parser used for the published predictions."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
from jinja2 import Template
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from ddi_data import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, LABEL_LIST, MODEL_NAME, SEED, load_and_process_ddi
from ddi_pipeline import load_adapter, save_json, strip_thinking


RELATION_SYNONYMS = {
    "mechanism": "mechanism", "mech": "mechanism", "药理机制": "mechanism",
    "effect": "effect", "eff": "effect", "药效影响": "effect", "药效": "effect",
    "advise": "advise", "advice": "advise", "adv": "advise", "用药建议": "advise",
    "int": "int", "interaction": "int", "一般相互作用": "int", "相互作用": "int",
    "none": "none", "no": "none", "无": "none", "无相互作用": "none",
    "n/a": "none", "null": "none",
}

def extract_relation_answer(text):
    text = strip_thinking(text).strip().lower()
    for token in text.replace(",", " ").replace(".", " ").replace(":", " ").split():
        if token in RELATION_SYNONYMS:
            return RELATION_SYNONYMS[token]
    for key in RELATION_SYNONYMS:
        if key in text:
            return RELATION_SYNONYMS[key]
    return text.split()[0] if text.split() else ""

@torch.no_grad()
def generate_batch(model, tokenizer, prompts, chat_template, max_new_tokens=32, batch_size=16):
    """Batch generation for much faster evaluation."""
    all_responses = []

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start:start + batch_size]

        # Render chat templates
        rendered = []
        for p in batch_prompts:
            r = chat_template.render(
                messages=[{"role": "user", "content": p}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            rendered.append(r)

        # Tokenize with padding
        inputs = tokenizer(
            rendered,
            return_tensors="pt",
            return_token_type_ids=False,
            padding=True,
            truncation=True,
            max_length=1024,
            add_special_tokens=False,
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

        for i in range(len(batch_prompts)):
            gen_ids = outputs[i][inputs["input_ids"].shape[1]:]
            response = tokenizer.decode(gen_ids, skip_special_tokens=True)
            all_responses.append(strip_thinking(response))

        if (start // batch_size) % 10 == 0:
            print(f"  [batch-eval] {min(start + batch_size, len(prompts))}/{len(prompts)}")

    return all_responses


GENERAL_QUESTIONS_EN = [
    {"question": "What is the capital of France?", "keywords": ["paris"]},
    {"question": "Who wrote Romeo and Juliet?", "keywords": ["shakespeare"]},
    {"question": "What planet is closest to the Sun?", "keywords": ["mercury"]},
    {"question": "In which year did World War II end?", "keywords": ["1945"]},
    {"question": "What is the largest ocean on Earth?", "keywords": ["pacific"]},
    {"question": "Who painted the Mona Lisa?", "keywords": ["leonardo", "da vinci"]},
    {"question": "What is 15 + 27?", "keywords": ["42"]},
    {"question": "What is the square root of 144?", "keywords": ["12"]},
    {"question": "What is 7 multiplied by 8?", "keywords": ["56"]},
    {"question": "What is the chemical symbol for water?", "keywords": ["h2o"]},
    {"question": "What is the largest organ in the human body?", "keywords": ["skin"]},
    {"question": "What gas do plants absorb from the atmosphere?", "keywords": ["co2", "carbon dioxide"]},
    {"question": "What is the speed of light in vacuum approximately?", "keywords": ["3", "300000"]},
    {"question": "What language is primarily spoken in Brazil?", "keywords": ["portuguese"]},
    {"question": "How many days are there in a leap year?", "keywords": ["366"]},
    {"question": "What is the boiling point of water in Celsius?", "keywords": ["100"]},
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--adapter-dir", type=Path,
                        help="Use a supplied adapter instead of the one selected in training_summary.json")
    parser.add_argument("--model-name", help="Base model ID or local model directory")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.adapter_dir:
        adapter = args.adapter_dir
        model_name = args.model_name or MODEL_NAME
        metadata = {}
    else:
        summary_file = args.output_dir / "training_summary.json"
        if not summary_file.is_file():
            parser.error("Train with ddi_pipeline.py first, or supply --adapter-dir.")
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        if "best_experiment" not in summary:
            parser.error("training_summary.json has no selected experiment. Finish training or supply --adapter-dir.")
        best = summary["best_experiment"]
        selected = summary["training_metrics"][best]
        adapter = args.output_dir / selected["adapter_path"]
        model_name = args.model_name or summary["model_name"]
        metadata = {
            "best_experiment": best,
            "validation_loss": selected["eval_loss"],
            "validation_perplexity": math.exp(selected["eval_loss"]),
            "icl_results": summary["icl_results"],
            "pre_training_general_zh": summary["pre_training_general_zh"],
        }
    if not (adapter / "adapter_config.json").is_file():
        parser.error(f"Expected adapter_config.json in {adapter}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.exit(1, "This evaluation requires a CUDA GPU with BF16 support.\n")
    torch.manual_seed(SEED)
    test = load_and_process_ddi(args.data_dir)["test"]
    model, tokenizer = load_adapter(model_name, adapter)
    tokenizer.padding_side = "left"
    template = Template(tokenizer.chat_template)

    responses = generate_batch(
        model, tokenizer, [ex["user_prompt"] for ex in test], template,
        max_new_tokens=32, batch_size=args.batch_size,
    )
    parsed = [extract_relation_answer(response) for response in responses]
    preds = [label if label in LABEL_LIST else "none" for label in parsed]
    golds = [ex["gold_label"] for ex in test]
    report = classification_report(golds, preds, labels=LABEL_LIST, zero_division=0, output_dict=True)
    errors = Counter(f"{g}->{p}" for g, p in zip(golds, preds) if g != p)
    acc = accuracy_score(golds, preds)
    macro_f1 = f1_score(golds, preds, labels=LABEL_LIST, average="macro", zero_division=0)
    print(f"Test accuracy {acc:.4f}, macro-F1 {macro_f1:.4f}")
    print(classification_report(golds, preds, labels=LABEL_LIST, zero_division=0))
    records = [
        {"sentence": ex["sentence"][:200], "drug1": ex["drug1"], "drug2": ex["drug2"],
         "gold": ex["gold_label"], "pred": pred, "raw_response": raw}
        for ex, pred, raw in zip(test, preds, responses)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "test_predictions.json", records)

    answers = generate_batch(
        model, tokenizer, [q["question"] for q in GENERAL_QUESTIONS_EN], template,
        max_new_tokens=64, batch_size=args.batch_size,
    )
    details = [
        {**q, "answer": answer, "correct": any(word.lower() in answer.lower() for word in q["keywords"])}
        for q, answer in zip(GENERAL_QUESTIONS_EN, answers)
    ]
    correct = sum(row["correct"] for row in details)
    results = {
        **metadata,
        "model_name": model_name,
        "fine_tuned": {"accuracy": acc, "f1_macro": macro_f1, "exact_match": acc},
        "label_order": LABEL_LIST,
        "confusion_matrix": confusion_matrix(golds, preds, labels=LABEL_LIST).tolist(),
        "classification_report": report,
        "error_patterns": dict(errors.most_common()),
        "post_training_general_en": {"correct": correct, "total": len(details),
                                     "accuracy": correct / len(details), "details": details},
    }
    save_json(args.output_dir / "final_results.json", results)
    print(f"Saved results and predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
