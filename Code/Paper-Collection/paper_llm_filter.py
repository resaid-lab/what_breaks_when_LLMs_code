import os, csv, torch, gc
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELS = [
    ("Llama3.3-70B", "meta-llama/Llama-3.3-70B-Instruct"),
    ("Mixtral-8x7B", "mistralai/Mixtral-8x7B-Instruct-v0.1"),
    ("DeepSeek-R1-Distill-Llama-70B", "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"),
]

PROMPT_TEMPLATE = """You are an expert in research paper classification.
Answer only "YES" or "NO".

Determine whether this research paper is primarily about
code generation, program synthesis, or AI systems that generate,
analyze, or assist with programming or source code.

Title and Abstract:
{content}

Answer:"""

HF_CACHE = f"/tmp/hf_models_{os.getenv('USER')}"
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE
os.makedirs(HF_CACHE, exist_ok=True)


def load_model(name, repo):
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

    prompt = PROMPT_TEMPLATE.format(content=text[:1500])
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


def filter_papers(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    for row in reader:
        row["votes"] = []

    for name, repo in MODELS:
        model, tokenizer = load_model(name, repo)
        if model is None:
            for row in reader:
                row["votes"].append("ERROR")
            continue

        print(f"\nClassifying all papers with {name} ...")
        for row in tqdm(reader, desc=f"{name}"):
            text = f"{row.get('title', '')}. {row.get('abstract', '')}"
            vote = classify(model, tokenizer, text)
            row["votes"].append(vote)

        del model, tokenizer
        free_memory()

    kept = []
    for row in reader:
        votes = row["votes"]
        yes_count = votes.count("YES")
        row["votes"] = ", ".join(votes)
        row["decision"] = "KEEP" if yes_count >= 2 else "REJECT"
        if row["decision"] == "KEEP":
            kept.append(row)

    out_file = csv_path.replace(".csv", "_filtered.csv")
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=reader[0].keys())
        writer.writeheader()
        writer.writerows(reader)


if __name__ == "__main__":
    for file in os.listdir("."):
        if file.endswith(".csv") and not file.endswith("_filtered.csv"):
            filter_papers(file)
    free_memory()
