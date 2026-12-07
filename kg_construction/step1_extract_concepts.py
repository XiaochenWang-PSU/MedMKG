#!/usr/bin/env python3
"""Step 1: two-stage concept extraction (MetaMap candidates + LLM selection).

Stage 1, entity linking: MetaMap maps every phrase of a report to candidate
UMLS concepts. MetaMap is rule-based and recall-oriented, so a phrase usually
gets several candidates, some of them wrong for a chest X-ray.

Stage 2, LLM disambiguation and relation extraction: the report and the
candidates go to an LLM, which picks the right concept for each phrase, drops
uninformative concepts, and labels how each concept relates to the image
(Positive / Negative / Uncertain). MedMKG used GPT-4o.

Output: <out-dir>/sSTUDY_extracted.txt, one file per report. The first line is
the report path; the rest is the raw LLM answer, which contains a
***start*** ... ***end*** block of "(CUI, Relation)" lines.

DATA USE: the report text is sent to the LLM endpoint you configure. Under the
PhysioNet data use agreement, MIMIC data must not go to a service that stores
or reviews it. Use a locally hosted model, or an API deployment with zero data
retention (see README.md).

Examples:
  # Print the MetaMap candidates and prompt for 3 reports, no LLM call
  python step1_extract_concepts.py --reports-dir work/prefiltered_reports \
      --out-dir work/extracted --metamap-dir /opt/public_mm --dry-run --limit 3

  # OpenAI-compatible endpoint, e.g. a local vLLM server
  python step1_extract_concepts.py --reports-dir work/prefiltered_reports \
      --out-dir work/extracted --metamap-dir /opt/public_mm \
      --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-70B-Instruct

  # Azure OpenAI deployment
  python step1_extract_concepts.py ... --azure-endpoint https://<resource>.openai.azure.com \
      --azure-api-version 2024-06-01 --model <deployment-name>
"""

import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import tempfile
import time

# The prompt used to build MedMKG, kept verbatim (including trailing spaces).
PROMPT_HEADER = """
    Given the following medical report describing a radiological image: 
    {report_text}

    The following phrases and their corresponding concept candidates were detected:
    """

PROMPT_INSTRUCTIONS = """
For each phrase, evaluate the concept candidates and select the most relevant concept based on the context provided in the report. Your decision should account for the specific context of a radiological image.

After selecting the appropriate concept for each phrase, classify the relation between the selected concept and the image using the following categories:

Positive - The concept is clearly represented in the image (e.g., anatomical structures, specific findings).
Neutral - Concepts that are structural, general terms (like "findings", "normal", "changes"), meta-concepts, adjectives, or unrelated to clinical insight.
Negative - The concept is the opposite of what is shown in the image (e.g., when the image shows no abnormalities but the concept implies pathology).
Uncertain - The concept's presence in the image is unclear based on the report (e.g., the reporter uses language like "possible" or "could be").
Return only concepts with a positive, negative, or uncertain relation. Do not include any neutral concepts in the final output.

Additionally, selected concepts include redundancy, such as description regarding general organ (e.g., “lung”), general intellectual concepts (e.g., “symptom”), or general concepts that may not be meaningful in the context of radiological analysis (e.g., “heart size”). Filter these concepts please.

In contrast, concepts with specified meaning indicating content of radiological images are preferred, such as “Bilateral extensive fibrotic changes” and “Acute pulmonary abnormalities”. Maintain these key concepts while filtering the irrelevant ones.

Provide the final output in the following format: 
***start*** 
(ConceptID(start with C), Relation) 
***end***

Ensure that:

Neutral concepts are excluded entirely from the output.
Concepts like "findings" and any general or structural terms are categorized as neutral and omitted.
Only key concepts containing specific findings or diagnosis results are preserved.
Double-check that each remaining concept is evaluated accurately based on the context of the radiological image.
"""

SYSTEM_MESSAGE = "You are a helpful assistant."


# --------------------------------------------------------------------------
# Stage 1: MetaMap
# --------------------------------------------------------------------------

def run_metamap(report_path: str, metamap_dir: str, extra_args) -> str:
    """Run MetaMap on one report file and return its human-readable output."""
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "metamap.out")
        cmd = [os.path.join(metamap_dir, "bin", "metamap"), "-I", *extra_args,
               os.path.abspath(report_path), out_path]
        proc = subprocess.run(cmd, cwd=metamap_dir, capture_output=True, text=True)
        log = (proc.stdout or "") + (proc.stderr or "")
        if "TAGGER Server" in log:
            raise RuntimeError("MetaMap cannot reach its tagger server. Start it with: "
                               f"{os.path.join(metamap_dir, 'bin', 'skrmedpostctl')} start")
        if proc.returncode != 0 or "MetaMap ERROR" in log or not os.path.exists(out_path):
            raise RuntimeError(f"MetaMap failed on {report_path}: {log.strip()[-500:]}")
        with open(out_path, "r", errors="ignore") as f:
            return f.read()


def parse_metamap_output(metamap_output: str):
    """Collect, for every phrase, the distinct concepts in its Meta Mappings.

    Returns a list of {"phrase": str, "candidates": [str]}; phrases without
    candidates are dropped. Candidates look like "C0018800:Cardiomegaly".
    """
    mentions = []
    mention = None
    lines = metamap_output.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("Phrase:"):
            if mention and mention["candidates"]:
                mentions.append(mention)
            mention = {"phrase": line.split("Phrase:", 1)[1].strip(), "candidates": set()}
        elif re.match(r"Meta Mapping \(\d+\):", line) and mention is not None:
            i += 1
            while i < len(lines) and re.match(r"^\s*\d+", lines[i]):
                parts = lines[i].strip().split("  ", 1)  # "<score>  <CUI>:<name> [<type>]"
                if len(parts) == 2:
                    mention["candidates"].add(parts[1].strip())
                i += 1
            continue
        i += 1
    if mention and mention["candidates"]:
        mentions.append(mention)
    for m in mentions:
        m["candidates"] = list(m["candidates"])
    return mentions


# --------------------------------------------------------------------------
# Stage 2: LLM
# --------------------------------------------------------------------------

def build_prompt(report_text: str, mentions) -> str:
    prompt = PROMPT_HEADER.format(report_text=report_text)
    for m in mentions:
        prompt += f"\n\nPhrase: {m['phrase']}\nCandidates:"
        for candidate in m["candidates"]:
            prompt += f"\n- {candidate}"
    return prompt + PROMPT_INSTRUCTIONS


def make_client(args):
    try:
        import openai
    except ImportError:
        sys.exit("Please install the OpenAI Python SDK: pip install 'openai>=1.0'")
    api_key = os.environ.get(args.api_key_env)
    if args.azure_endpoint:
        return openai.AzureOpenAI(azure_endpoint=args.azure_endpoint,
                                  api_version=args.azure_api_version,
                                  api_key=api_key)
    if not api_key and not args.base_url:
        sys.exit(f"Set the {args.api_key_env} environment variable, or pass --base-url "
                 "for a local OpenAI-compatible server.")
    return openai.OpenAI(base_url=args.base_url, api_key=api_key or "EMPTY")


def ask_llm(client, model: str, prompt: str, retries: int) -> str:
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": SYSTEM_MESSAGE},
                          {"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content
        except Exception as e:  # rate limits, timeouts
            if attempt == retries:
                raise
            wait = min(60, 2 ** attempt)
            print(f"LLM call failed ({e}); retrying in {wait}s")
            time.sleep(wait)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def output_path_for(report_path: str, out_dir: str) -> str:
    name = os.path.basename(report_path).replace(".txt", "_extracted.txt")
    return os.path.join(out_dir, name)


def process_report(report_path, args, client):
    out_path = output_path_for(report_path, args.out_dir)
    if os.path.exists(out_path):
        return "skip"
    with open(report_path, "r") as f:
        report_text = f.read()
    mentions = parse_metamap_output(run_metamap(report_path, args.metamap_dir, args.metamap_args))
    prompt = build_prompt(report_text, mentions)
    if args.dry_run:
        print(f"===== {report_path}\n{prompt}\n")
        return "dry"
    answer = ask_llm(client, args.model, prompt, args.retries)
    tmp = out_path + ".part"
    with open(tmp, "w") as f:
        f.write(report_path + "\n" + answer)
    os.replace(tmp, out_path)
    return "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports-dir", required=True, help="Output folder of step 0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--metamap-dir", required=True,
                    help="MetaMap installation folder (public_mm)")
    ap.add_argument("--metamap-args", nargs="*", default=[],
                    help="Extra MetaMap options. MedMKG used only -I, the default.")
    ap.add_argument("--model", default="gpt-4o", help="Model or Azure deployment name")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible endpoint, e.g. a local vLLM server")
    ap.add_argument("--azure-endpoint", default=None, help="Azure OpenAI endpoint")
    ap.add_argument("--azure-api-version", default="2024-06-01")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY",
                    help="Environment variable that holds the API key")
    ap.add_argument("--workers", type=int, default=8, help="Reports processed in parallel")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="Only the first N reports")
    ap.add_argument("--dry-run", action="store_true",
                    help="Run MetaMap and print the prompts, without calling the LLM")
    args = ap.parse_args()

    reports = []
    for dirpath, _, files in os.walk(args.reports_dir):
        reports.extend(os.path.join(dirpath, f) for f in files if f.endswith(".txt"))
    reports.sort()
    if args.limit:
        reports = reports[: args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{len(reports)} reports; output in {args.out_dir}")

    client = None if args.dry_run else make_client(args)
    if args.dry_run:
        args.workers = 1

    counts = {"ok": 0, "skip": 0, "dry": 0, "fail": 0}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_report, r, args, client): r for r in reports}
        for n, fut in enumerate(cf.as_completed(futures), 1):
            try:
                counts[fut.result()] += 1
            except Exception as e:
                counts["fail"] += 1
                print(f"Failed: {futures[fut]}: {e}")
            if n % 500 == 0:
                print(f"[{n}/{len(reports)}] {counts}", flush=True)
    print(f"Done: {counts}. Re-run the same command to retry failed reports.")


if __name__ == "__main__":
    main()
