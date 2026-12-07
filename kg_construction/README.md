# Building MedMKG: the construction pipeline

This folder contains the code that builds the MedMKG knowledge graph
(`MedMKG.csv`) and its image index (`image_mapping.csv`) from MIMIC-CXR. Its
core is a **two-stage concept extraction**: MetaMap links report phrases to
candidate UMLS concepts (stage 1), and an LLM picks the right concept for each
phrase and labels its relation to the image (stage 2).

```
MIMIC-CXR reports
  │  step0_select_reports.py      keep FINDINGS + IMPRESSION, drop near-duplicate reports
  ▼
representative reports
  │  step1_extract_concepts.py    stage 1: MetaMap → candidate UMLS concepts per phrase
  │                               stage 2: LLM → chosen concept + Positive/Negative/Uncertain
  ▼
one LLM answer per report
  │  step2_collect_extractions.py parse the answers
  ▼
image_concepts.json
  │  step3_build_graph.py         semantic-type filter, NaF image selection,
  │                               UMLS concept-concept relations, cleaning
  ▼
MedMKG.csv
  │  step4_image_mapping.py       pick one image per report (AP > PA > other)
  ▼
image_mapping.csv
```

You only need this folder to **rebuild or extend** the graph (new UMLS release,
new reports, another LLM). To **use** MedMKG, download the released files and
images instead (see [../DATA_DOWNLOAD.md](../DATA_DOWNLOAD.md)).

---

## What you need

| Resource | Used in | How to get it |
|---|---|---|
| MIMIC-CXR 2.0.0 reports (`mimic-cxr-reports` / `files/pXX/.../sSTUDY.txt`) | steps 0–1 | Credentialed access on [PhysioNet](https://physionet.org/content/mimic-cxr/2.0.0/) |
| MIMIC-CXR-JPG 2.0.0 `mimic-cxr-2.0.0-metadata.csv.gz` | step 4 | Credentialed access on [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) (the images themselves are not needed to build the graph) |
| UMLS Metathesaurus 2020AA: `MRCONSO.RRF`, `MRSTY.RRF`, `MRREL.RRF` | step 3 | [UMLS license](https://www.nlm.nih.gov/research/umls/) (free), then download the release from the UMLS Terminology Services |
| MetaMap 2020 (`public_mm`) with Java | step 1 | [MetaMap download](https://lhncbc.nlm.nih.gov/ii/tools/MetaMap.html) (needs the UMLS license) |
| An LLM endpoint (MedMKG used GPT-4o) | step 1 | See [Data use](#data-use-read-before-step-1) |
| Python 3.8+, packages in `requirements.txt` | all | `pip install -r requirements.txt` |

A GPU speeds up step 0 but is not required. Steps 2–4 run on a CPU in minutes.

---

## Data use: read before step 1

Step 1 sends the text of each report to the LLM endpoint you configure. Under
the PhysioNet data use agreement, MIMIC data **must not** be sent to a service
that may store it, use it for training, or let humans review it. See
PhysioNet's guidance on
[responsible use of MIMIC data with LLMs](https://physionet.org/news/post/llm-responsible-use/).
In practice:

- **Locally hosted model (recommended by PhysioNet):** serve an open model with
  an OpenAI-compatible server such as vLLM, and pass `--base-url`.
- **Cloud API:** only with a deployment whose settings guarantee zero data
  retention, no training on your data and no human review (for example an
  Azure OpenAI deployment with the required opt-outs). Check this yourself.
  Public chat interfaces are not allowed.

Also do not commit or share any intermediate file of this pipeline (reports,
MetaMap output, LLM answers). They are derived from MIMIC and fall under the
same agreement.

---

## Step 0: select representative reports

```bash
python step0_select_reports.py \
    --reports-dir /path/to/physionet.org/files/mimic-cxr/2.0.0/files \
    --out-dir work/prefiltered_reports
```

Each report is reduced to its FINDINGS and IMPRESSION sections and encoded with
the text encoder of [MedCSP-CLIP](https://huggingface.co/xcwangpsu/MedCSP_clip).
DBSCAN (`--eps 1.2`, `--min-samples 1`) groups reports that say nearly the same
thing, and the report closest to each cluster centroid is kept. This avoids
many redundant edges in the graph. Output: `work/prefiltered_reports/pXX/pSUBJECT/sSTUDY.txt`.

DBSCAN on all MIMIC-CXR reports needs a lot of memory. Try `--limit 2000` first.

## Step 1: two-stage concept extraction (MetaMap + LLM)

**Set up MetaMap once.** Install MetaMap 2020 by following its instructions
(`./bin/install.sh` in `public_mm`). MetaMap needs its part-of-speech tagger
server, which needs Java:

```bash
/path/to/public_mm/bin/skrmedpostctl start   # stop it later with: skrmedpostctl stop
```

**Check the setup without calling the LLM.** This runs MetaMap on three reports
and prints the prompts:

```bash
python step1_extract_concepts.py \
    --reports-dir work/prefiltered_reports --out-dir work/extracted \
    --metamap-dir /path/to/public_mm --dry-run --limit 3
```

**Run it.** Pick one way to reach your model:

```bash
# Local OpenAI-compatible server (e.g. vLLM)
python step1_extract_concepts.py \
    --reports-dir work/prefiltered_reports --out-dir work/extracted \
    --metamap-dir /path/to/public_mm \
    --base-url http://localhost:8000/v1 --model <served-model-name>

# Azure OpenAI deployment (key in AZURE_OPENAI_API_KEY)
python step1_extract_concepts.py \
    --reports-dir work/prefiltered_reports --out-dir work/extracted \
    --metamap-dir /path/to/public_mm \
    --azure-endpoint https://<resource>.openai.azure.com --azure-api-version 2024-06-01 \
    --api-key-env AZURE_OPENAI_API_KEY --model <deployment-name>
```

How it works, for each report:

1. **Stage 1, MetaMap entity linking.** `metamap -I` maps every phrase to
   candidate UMLS concepts, e.g. `C0747635:Left pleural effusion [Finding]`.
   All distinct candidates across a phrase's Meta Mappings are kept.
2. **Stage 2, LLM disambiguation and relation extraction.** The report and the
   candidate list go to the LLM with the prompt in
   `step1_extract_concepts.py` (the exact prompt used for MedMKG). The LLM picks
   one concept per phrase, drops general or uninformative ones ("findings",
   "lung", "heart size", ...) and labels each kept concept:
   - **Positive**: visible in the image;
   - **Negative**: the image shows the opposite (e.g. "no pneumothorax");
   - **Uncertain**: the report hedges ("possible", "could be").

The answer is saved as `work/extracted/sSTUDY_extracted.txt`. Reports that are
already done are skipped, so you can stop and re-run the command at any time.
`--workers` sets how many reports run in parallel (default 8).

## Step 2: collect the answers

```bash
python step2_collect_extractions.py --extracted-dir work/extracted --out work/image_concepts.json
```

Reads the `***start*** ... ***end***` block of every answer and keeps
`(CUI, relation)` pairs with relation Positive, Negative or Uncertain.

## Step 3: build the graph

First load the UMLS tables into SQLite (once; MRREL is large, so this takes a
while and needs several GB of disk):

```bash
python build_umls_db.py --meta-dir /path/to/2020AA/META --out work/umls.db
```

Then:

```bash
python step3_build_graph.py --image-concepts work/image_concepts.json \
    --umls-db work/umls.db --out-dir work/graph
```

1. **Semantic-type filtering.** Concepts of overly abstract UMLS semantic types
   are removed (Occupation or Discipline, Intellectual Product, Conceptual
   Entity, Idea or Concept, Temporal / Qualitative / Quantitative / Functional
   Concept, Body System, organizations, groups, ...; the full list is in the
   script and in the paper appendix).
2. **Neighbor-aware filtering (NaF).** Each image gets a score that adds up, over
   its (concept, relation) neighbors, how rare the concept is across images.
   Images are added in descending score order until every concept is covered by
   at least one image. This keeps the graph compact while losing no concept.
3. **Image-concept edges** `(I<study_id>, POSITIVE|NEGATIVE|UNCERTAIN, CUI)` for
   the selected images.
4. **Concept-concept edges** from UMLS MRREL (the `RELA` label, e.g. `isa`,
   `has_finding_site`, `part_of`) between the remaining concepts.
5. **Cleaning.** Self-loops, duplicates, and edges whose concept has no usable
   English name are removed; `Head_Name` and `Tail_Name` are added.

Outputs: `work/graph/MedMKG.csv` and `work/graph/image_ids.csv`.

## Step 4: map reports to images

```bash
python step4_image_mapping.py --image-ids work/graph/image_ids.csv \
    --metadata /path/to/physionet.org/files/mimic-cxr-jpg/2.0.0/mimic-cxr-2.0.0-metadata.csv.gz \
    --out work/graph/image_mapping.csv
```

Each report (study) is linked to one image: the first AP image, else the first
PA image, else a random image of the study (seeded with `--seed`). Output:
`image_mapping.csv` with `IID, Image_Path`, the same format as the released file.

---

## Files

| File | Purpose |
|---|---|
| `step0_select_reports.py` | Report section extraction, MedCSP-CLIP encoding, DBSCAN de-duplication |
| `step1_extract_concepts.py` | MetaMap candidates + LLM disambiguation and relation labels |
| `step2_collect_extractions.py` | Parse LLM answers into `image_concepts.json` |
| `step3_build_graph.py` | Semantic-type filter, NaF, UMLS relations, cleaning → `MedMKG.csv` |
| `step4_image_mapping.py` | One image per report → `image_mapping.csv` |
| `build_umls_db.py` | Load MRCONSO / MRSTY / MRREL into SQLite |
| `requirements.txt` | Python packages for steps 0–1 |
