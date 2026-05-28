import csv
import re
import os


def filter_papers_intersection():
    input_file = "master_dataset.csv"
    output_file = "filtered_safety_code_papers.csv"

    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Please run the downloader script first.")
        return

    safety_keywords = [
        "safe",
        "security",
        "fairness",
        "bias",
        "responsible",
        "jailbreak",
        "vulnerability",
        "risk",
        "trust",
        "alignment",
        "adversarial",
        "attack",
        "defense",
        "robust",
        "reliable",
        "accountable",
        "transparent",
        "ethical",
        "malicious",
        "harm",
        "unsafe",
        "insecure",
        "unfair",
        "discriminat",
        "exploit",
        "leak",
        "privacy",
    ]
    safety_patterns = [
        rf"\b{kw}\w*" if kw == "discriminat" else rf"\b{kw}\b" for kw in safety_keywords
    ]
    safety_regex = re.compile("|".join(safety_patterns), re.IGNORECASE)

    target_patterns = [r"\bcode\w*", r"\bprogram\w*", r"\bagent\w*"]
    code_regex = re.compile("|".join(target_patterns), re.IGNORECASE)

    total_scanned = 0
    total_matched = 0

    with open(input_file, "r", encoding="utf-8") as infile, open(
        output_file, "w", newline="", encoding="utf-8"
    ) as outfile:

        reader = csv.DictReader(infile)
        writer = csv.DictWriter(outfile, fieldnames=reader.fieldnames)
        writer.writeheader()

        for row in reader:
            total_scanned += 1
            text_to_search = f"{row.get('title', '')} {row.get('abstract', '')}"

            if safety_regex.search(text_to_search) and code_regex.search(
                text_to_search
            ):
                writer.writerow(row)
                total_matched += 1


if __name__ == "__main__":
    filter_papers_intersection()
