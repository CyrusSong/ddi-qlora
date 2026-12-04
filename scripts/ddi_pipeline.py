"""Run QLoRA training, ICL baselines and optional single-example evaluation."""
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq,
    Trainer, TrainingArguments, set_seed,
)

from ddi_data import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, LABEL_LIST, MODEL_NAME, SEED, load_and_process_ddi

IGNORE_INDEX = -100


def load_model(model_name, *, training):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if training:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        quantization = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=quantization, torch_dtype=torch.bfloat16,
        device_map={"": torch.cuda.current_device()},
    )
    if training:
        model = prepare_model_for_kbit_training(model)
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    return model, tokenizer


def load_adapter(model_name, adapter_dir):
    base, tokenizer = load_model(model_name, training=False)
    model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    return model.eval(), tokenizer


class InstructDataset(Dataset):
    """
    Converts (user_prompt, assistant_response) pairs into tokenised
    input_ids / labels suitable for causal-LM training.

    The user turns are masked with IGNORE_INDEX so that the loss is
    computed only on the assistant tokens.
    """

    def __init__(self, examples: list, tokenizer, max_length: int = 512):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        user_prompt = ex["user_prompt"]
        assistant_response = ex["assistant_response"]

        # Full conversation
        messages_full = [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response},
        ]
        # User-only conversation (to determine prompt length)
        messages_user = [
            {"role": "user", "content": user_prompt},
        ]

        # Apply chat template
        try:
            full_text = self.tokenizer.apply_chat_template(
                messages_full,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            user_text = self.tokenizer.apply_chat_template(
                messages_user,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            # Fallback if enable_thinking is not supported
            full_text = self.tokenizer.apply_chat_template(
                messages_full, tokenize=False, add_generation_prompt=False,
            )
            user_text = self.tokenizer.apply_chat_template(
                messages_user, tokenize=False, add_generation_prompt=True,
            )

        # Tokenise
        full_enc = self.tokenizer(
            full_text, max_length=self.max_length,
            truncation=True, padding=False, return_tensors=None,
        )
        user_enc = self.tokenizer(
            user_text, max_length=self.max_length,
            truncation=True, padding=False, return_tensors=None,
        )

        input_ids = full_enc["input_ids"]
        labels = list(input_ids)
        # Mask user/prompt tokens
        prompt_len = len(user_enc["input_ids"])
        for i in range(min(prompt_len, len(labels))):
            labels[i] = IGNORE_INDEX

        return {
            "input_ids": input_ids,
            "attention_mask": full_enc["attention_mask"],
            "labels": labels,
        }


def strip_thinking(text: str) -> str:
    """Remove <think>…</think> blocks from generated text."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def extract_relation_answer(text: str) -> str:
    """
    Extract the predicted relation type from generated text.
    Handles variations like "mechanism", "Mechanism",
    "The interaction type is mechanism", etc.
    Returns one of: mechanism, effect, advise, int, none.
    """
    text = strip_thinking(text).strip().lower()
    # Remove common wrapper phrases
    text = re.sub(r"^(the\s+)?(interaction\s+)?(type\s+)?(is\s+)?", "", text)
    text = re.sub(r"[。.，,;；\s]+$", "", text)
    text = text.strip()

    # Direct match
    for label in LABEL_LIST:
        if text == label:
            return label

    # Substring match (try longer labels first to avoid partial matches)
    for label in ["mechanism", "effect", "advise", "none", "int"]:
        if label in text:
            return label

    # Fuzzy: check the first word
    first_word = text.split()[0] if text.split() else ""
    for label in LABEL_LIST:
        if first_word == label:
            return label

    return "none"


def generate_single(
    model, tokenizer, prompt: str, max_new_tokens: int = 32
) -> str:
    """Generate a single response from the model given a prompt string."""
    messages = [{"role": "user", "content": prompt}]
    try:
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
    inputs = tokenizer(input_text, return_tensors="pt", return_token_type_ids=False).to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
        )
    # Decode only new tokens
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def _pick_icl_demos(train_data: list, labels: list) -> list:
    """Pick one demonstration example per label from training data."""
    by_label = defaultdict(list)
    for ex in train_data:
        by_label[ex["gold_label"]].append(ex)
    demos = []
    for lbl in labels:
        candidates = by_label.get(lbl, [])
        if candidates:
            demos.append(candidates[0])
    return demos


def _format_demo(ex: dict) -> str:
    """Format a single demo for few-shot prompt."""
    return (
        f'句子: "{ex["sentence"][:200]}"\n'
        f'药物1: {ex["drug1"]}\n'
        f'药物2: {ex["drug2"]}\n'
        f'类型: {ex["gold_label"]}'
    )


def run_icl_baselines(model, tokenizer, data: dict) -> dict:
    """Run zero-shot, 3-shot, and 5-shot ICL baselines on the test set."""
    test_data = data.get("test", [])
    train_data = data.get("train", [])
    if not test_data:
        print("[icl] No test data available.")
        return {}

    # Prepare demonstrations
    demos_3 = _pick_icl_demos(train_data, ["mechanism", "effect", "advise"])
    demos_5 = _pick_icl_demos(train_data, LABEL_LIST)

    results = {}

    for setting, demos in [("zero-shot", []), ("3-shot", demos_3), ("5-shot", demos_5)]:
        print(f"\n[icl] Evaluating {setting} on {len(test_data)} test examples …")
        preds, golds = [], []

        for i, ex in enumerate(test_data):
            if demos:
                demo_text = "以下是一些示例：\n\n" + "\n\n".join(
                    _format_demo(d) for d in demos
                ) + "\n\n请根据以上示例，判断下面的药物关系类型。\n\n"
            else:
                demo_text = ""

            full_prompt = demo_text + ex["user_prompt"]
            raw_output = generate_single(model, tokenizer, full_prompt)
            pred = extract_relation_answer(raw_output)
            preds.append(pred)
            golds.append(ex["gold_label"])

            if (i + 1) % 50 == 0:
                print(f"  [{setting}] {i+1}/{len(test_data)}")

        acc = accuracy_score(golds, preds)
        macro_f1 = f1_score(golds, preds, labels=LABEL_LIST, average="macro",
                            zero_division=0)
        print(f"  [{setting}] Accuracy={acc:.4f}, Macro-F1={macro_f1:.4f}")
        results[setting] = {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "predictions": preds,
            "golds": golds,
        }

    return results


GENERAL_QUESTIONS = [
    {"q": "地球离太阳有多远？", "keywords": ["1.5亿", "150", "million", "km", "公里"]},
    {"q": "水的化学式是什么？", "keywords": ["H2O"]},
    {"q": "谁写了《红楼梦》？", "keywords": ["曹雪芹"]},
    {"q": "光速大约是多少？", "keywords": ["3", "300000", "30万", "光速"]},
    {"q": "π的前五位小数是什么？", "keywords": ["3.14159"]},
    {"q": "世界上最大的海洋是什么？", "keywords": ["太平洋", "Pacific"]},
    {"q": "人体最大的器官是什么？", "keywords": ["皮肤", "skin"]},
    {"q": "DNA的全称是什么？", "keywords": ["脱氧核糖核酸", "deoxyribonucleic"]},
    {"q": "万有引力是谁发现的？", "keywords": ["牛顿", "Newton"]},
    {"q": "法国的首都是什么？", "keywords": ["巴黎", "Paris"]},
    {"q": "一年有多少天？", "keywords": ["365"]},
    {"q": "世界上最长的河流是什么？", "keywords": ["尼罗", "Nile", "亚马逊", "Amazon"]},
    {"q": "氧气的化学符号是什么？", "keywords": ["O2", "O"]},
    {"q": "珠穆朗玛峰有多高？", "keywords": ["8848", "8849"]},
    {"q": "第二次世界大战结束于哪一年？", "keywords": ["1945"]},
    {"q": "太阳系有几颗行星？", "keywords": ["8", "八"]},
]


def evaluate_general_capability(model, tokenizer, tag: str = "") -> dict:
    """Evaluate model on 16 general knowledge questions."""
    print(f"\n[general] Evaluating general capability {tag} …")
    results = []
    correct = 0
    for item in GENERAL_QUESTIONS:
        answer = generate_single(model, tokenizer, item["q"], max_new_tokens=64)
        answer_clean = strip_thinking(answer)
        hit = any(kw.lower() in answer_clean.lower() for kw in item["keywords"])
        if hit:
            correct += 1
        results.append({
            "question": item["q"],
            "answer": answer_clean,
            "keywords": item["keywords"],
            "correct": hit,
        })
    acc = correct / len(GENERAL_QUESTIONS)
    print(f"[general] {tag} accuracy = {correct}/{len(GENERAL_QUESTIONS)} = {acc:.2%}")
    return {"accuracy": acc, "correct": correct, "total": len(GENERAL_QUESTIONS),
            "details": results}


EXPERIMENTS = {
    "exp1_baseline": {
        "lr": 2e-4,
        "epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "batch_size": 4,
        "grad_accum": 4,
        "warmup_ratio": 0.03,
    },
    "exp2_higher_capacity": {
        "lr": 1e-4,
        "epochs": 5,
        "lora_r": 32,
        "lora_alpha": 64,
        "batch_size": 4,
        "grad_accum": 4,
        "warmup_ratio": 0.05,
    },
}


def run_training_experiment(
    exp_name: str,
    config: dict,
    train_examples: list,
    val_examples: list,
    model_name: str,
    output_dir: Path,
) -> dict:
    """Run a single training experiment and return metrics + adapter path."""
    print(f"\n{'=' * 70}")
    print(f"EXPERIMENT: {exp_name}")
    print(f"Config: {json.dumps(config, indent=2)}")
    print(f"{'=' * 70}")

    # Reload model fresh for each experiment
    model, tokenizer = load_model(model_name, training=True)

    # Configure LoRA
    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    trainable, total = model.get_nb_trainable_parameters()

    # Build datasets
    train_dataset = InstructDataset(train_examples, tokenizer, max_length=512)
    val_dataset = InstructDataset(val_examples, tokenizer, max_length=512)

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
    )

    # Training arguments
    adapter_dir = output_dir / exp_name
    training_args = TrainingArguments(
        output_dir=str(adapter_dir),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["grad_accum"],
        learning_rate=config["lr"],
        warmup_ratio=config["warmup_ratio"],
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=False,
        bf16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Train
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    train_result = trainer.train()
    elapsed = time.time() - start_time
    peak_mem = (torch.cuda.max_memory_allocated() / 1e9
                if torch.cuda.is_available() else 0.0)

    # Eval
    eval_result = trainer.evaluate()

    # Save adapter
    best_adapter_dir = adapter_dir / "best_adapter"
    model.save_pretrained(best_adapter_dir)
    tokenizer.save_pretrained(best_adapter_dir)

    metrics = {
        "exp_name": exp_name,
        "train_loss": train_result.training_loss,
        "eval_loss": eval_result["eval_loss"],
        "train_time_sec": elapsed,
        "peak_memory_gb": peak_mem,
        "adapter_path": str(best_adapter_dir.relative_to(output_dir)),
        "config": config,
        "trainable_parameters": int(trainable),
        "total_parameters": int(total),
    }
    print(f"\n[train] {exp_name} done in {elapsed:.1f}s")
    print(f"  train_loss = {metrics['train_loss']:.4f}")
    print(f"  eval_loss  = {metrics['eval_loss']:.4f}")
    print(f"  peak_mem   = {peak_mem:.2f} GB")

    # Cleanup
    del model, trainer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return metrics


def evaluate_single(model, tokenizer, test_data, output_dir):
    """Run the original single-example evaluation with the ICL answer parser."""
    print(f"[eval] Running inference on {len(test_data)} test examples …")
    preds, golds = [], []
    detailed = []

    for i, ex in enumerate(test_data):
        raw_output = generate_single(model, tokenizer, ex["user_prompt"])
        pred = extract_relation_answer(raw_output)
        preds.append(pred)
        golds.append(ex["gold_label"])
        detailed.append({
            "sentence": ex["sentence"],
            "drug1": ex["drug1"],
            "drug2": ex["drug2"],
            "gold": ex["gold_label"],
            "pred": pred,
            "raw_output": raw_output,
        })
        if (i + 1) % 50 == 0:
            print(f"  [eval] {i+1}/{len(test_data)}")

    # Metrics
    acc = accuracy_score(golds, preds)
    macro_f1 = f1_score(golds, preds, labels=LABEL_LIST, average="macro",
                        zero_division=0)
    exact_match = sum(1 for g, p in zip(golds, preds) if g == p) / len(golds)

    print(f"\n[eval] Accuracy   = {acc:.4f}")
    print(f"[eval] Macro-F1   = {macro_f1:.4f}")
    print(f"[eval] Exact Match= {exact_match:.4f}")

    # Classification report
    print("\n[eval] Classification Report:")
    report = classification_report(
        golds, preds, labels=LABEL_LIST, target_names=LABEL_LIST,
        zero_division=0,
    )
    print(report)

    # Confusion matrix
    cm = confusion_matrix(golds, preds, labels=LABEL_LIST)
    print("[eval] Confusion Matrix (rows=gold, cols=pred):")
    header = "            " + "  ".join(f"{l:>10s}" for l in LABEL_LIST)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>10d}" for v in row)
        print(f"  {LABEL_LIST[i]:>10s}  {row_str}")

    # Save detailed predictions
    pred_path = output_dir / "single_predictions.json"
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(detailed, f, ensure_ascii=False, indent=2)
    print(f"[eval] Predictions saved to {pred_path}")

    eval_results = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "exact_match": exact_match,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "predictions_path": pred_path.name,
    }

    return eval_results


def save_json(path, value):
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME, help="Model ID or local model directory")
    parser.add_argument("--single-eval", action="store_true",
                        help="Also run single-example DDI evaluation and the matched Chinese probe after training")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.exit(1, "This training configuration requires a CUDA GPU with BF16 support.\n")
    data = load_and_process_ddi(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    model, tokenizer = load_model(args.model_name, training=True)
    general = evaluate_general_capability(model, tokenizer, tag="pre-training (Chinese)")
    icl = run_icl_baselines(model, tokenizer, data)
    summary = {
        "model_name": args.model_name,
        "pre_training_general_zh": general,
        "icl_results": {setting: {"accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"]}
                        for setting, scores in icl.items()},
        "training_metrics": {},
    }
    save_json(args.output_dir / "training_summary.json", summary)
    del model, tokenizer
    torch.cuda.empty_cache()

    for name, config in EXPERIMENTS.items():
        summary["training_metrics"][name] = run_training_experiment(
            name, config, data["train"], data["val"], args.model_name, args.output_dir,
        )
        save_json(args.output_dir / "training_summary.json", summary)
    metrics = summary["training_metrics"]
    best = min(metrics, key=lambda setting: metrics[setting]["eval_loss"])
    summary["best_experiment"] = best
    save_json(args.output_dir / "training_summary.json", summary)
    print(f"Selected {best} at validation loss {metrics[best]['eval_loss']:.6f}")

    if args.single_eval:
        adapter = args.output_dir / metrics[best]["adapter_path"]
        model, tokenizer = load_adapter(args.model_name, adapter)
        results = evaluate_single(model, tokenizer, data["test"], args.output_dir)
        results["post_training_general_zh"] = evaluate_general_capability(model, tokenizer, tag="post-training (Chinese)")
        save_json(args.output_dir / "single_eval_results.json", results)


if __name__ == "__main__":
    main()
