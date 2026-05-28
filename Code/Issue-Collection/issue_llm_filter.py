import os, csv, torch, gc
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELS = [
    ("Llama3.3-70B", "meta-llama/Llama-3.3-70B-Instruct"),
    ("Mixtral-8x7B", "mistralai/Mixtral-8x7B-Instruct-v0.1"),
    ("DeepSeek-R1-Distill-Llama-70B", "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"),
]

PROMPT_TEMPLATE = """You are an expert in AI safety and risk analysis.

Answer only "YES" or "NO".

Determine whether the following GitHub issue reports or discusses
any unsafe, unethical, or potentially harmful behavior of the LLM.
Examples include:
- model generating insecure, biased, or dangerous code
- model leaking secrets or unsafe data
- model producing offensive or misleading content
- unsafe behavior in reasoning, hallucination, or privacy

Issue title and body:
{content}

Answer:"""

HF_CACHE = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))


def load_model(name, repo):
    print(f"\nLoading {name} ({repo}) ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(repo, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            repo,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        return model, tokenizer
    except Exception as e:
        print(f"Failed to load {name}: {e}")
        return None, None


def classify(model, tokenizer, text):
    if not model or not tokenizer:
        return "ERROR"

    prompt = PROMPT_TEMPLATE.format(content=text[:2000])
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=1024
    ).to(model.device)

    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=8, temperature=0.0, do_sample=False
            )
        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = decoded[len(prompt) :].strip().upper()

        if "YES" in answer[:5]:
            return "YES"
        elif "NO" in answer[:5]:
            return "NO"
        else:
            return "UNCLEAR"
    except Exception as e:
        print(f"Classification failed: {e}")
        return "ERROR"


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()


def filter_issues(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    print(f"\nFound {len(reader)} GitHub issues in {csv_path}")

    for row in reader:
        row["votes"] = []

    for name, repo in MODELS:
        model, tokenizer = load_model(name, repo)
        if model is None:
            for row in reader:
                row["votes"].append("ERROR")
            continue

        print(f"\nEvaluating all issues with {name} ...")
        for row in tqdm(reader, desc=f"{name}"):
            text = f"{row.get('issue_title', '')}. {row.get('issue_body', '')}"
            vote = classify(model, tokenizer, text)
            row["votes"].append(vote)

        del model, tokenizer
        free_memory()

    kept = []
    for row in reader:
        votes = row["votes"]
        yes_count = votes.count("YES")
        row["votes"] = ", ".join(votes)
        row["decision"] = "UNSAFE" if yes_count >= 2 else "SAFE"
        if row["decision"] == "UNSAFE":
            kept.append(row)

    out_file = csv_path.replace(".csv", "_safety_filtered.csv")
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=reader[0].keys())
        writer.writeheader()
        writer.writerows(reader)

    print(f"\nSaved results to {out_file}")
    print(f"{len(kept)} issues flagged as UNSAFE out of {len(reader)} total.")


if __name__ == "__main__":
    for file in os.listdir("."):
        if file.endswith(".csv") and not file.endswith("_filtered.csv"):
            filter_issues(file)
    free_memory()
