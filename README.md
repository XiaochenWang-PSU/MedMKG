
# MedMKG: Medical Multimodal Knowledge Graph

We introduce **MedMKG**, a a **Med**ical **M**ultimodal Knowledge Graph that seamlessly fuses clinical concepts with medical images.  
MedMKG is constructed via a multi-stage pipeline that accurately identifies and disambiguates medical concepts while extracting their interrelations.  
To ensure the conciseness of the resulting graph, we further employ a pruning strategy based on our novel Neighbor-aware Filtering (NaF) algorithm.

---

## 📂 Provided Files

This repository contains:
- `MedMKG.csv` — biomedical triplets: Head, Relation, Tail, Head_Name, Tail_Name
- `image_mapping.csv` — image ID to **relative path** mappings
- `kg_construction/` — code that builds MedMKG from MIMIC-CXR (MetaMap entity linking + LLM concept disambiguation and relation extraction, NaF image filtering, UMLS relations); see [Knowledge Graph Construction](#knowledge-graph-construction)
- `scripts/download_mimic_subset.py` — downloads only the MIMIC-CXR-JPG images MedMKG uses; see [DATA_DOWNLOAD.md](DATA_DOWNLOAD.md)

**Note:** The images themselves are **not included**. You do **not** need the full 570 GB MIMIC-CXR-JPG: with your own PhysioNet access, [`scripts/download_mimic_subset.py`](scripts/download_mimic_subset.py) downloads only the 22,671 images MedMKG uses (~38 GB), or only the 4,868 images that appear in the triplets (~8 GB). See **[DATA_DOWNLOAD.md](DATA_DOWNLOAD.md)** for step-by-step instructions.


## 📦 About MIMIC-CXR-JPG

**MIMIC-CXR-JPG** is a large publicly available dataset of chest radiographs in JPEG format, sourced from the Beth Israel Deaconess Medical Center in Boston.

- **URL:** [https://physionet.org/content/mimic-cxr-jpg/2.0.0/](https://physionet.org/content/mimic-cxr-jpg/2.0.0/) (`image_mapping.csv` uses version 2.0.0 paths)
- **Total uncompressed size:** 570.3 GB (the MedMKG subset is ~38 GB)

### Access Instructions

To use the image data, you **must** request access and agree to the data use agreement, which includes:
1. You will **not share the data**.
2. You will **not attempt to reidentify individuals**.
3. Any publication using the data will **make the relevant code available**.

**Download only the MedMKG images (recommended):**

```bash
# Test with 5 images, then drop --limit to download all 22,671 (~38 GB)
python scripts/download_mimic_subset.py --user YOUR_PHYSIONET_USERNAME --out /path/to/medmkg_data --limit 5

# Check that everything arrived
python scripts/download_mimic_subset.py --method verify --out /path/to/medmkg_data
```

Then use `/path/to/medmkg_data` as `local_root` below. Full instructions, a plain `wget` alternative, Google Cloud access and troubleshooting are in [DATA_DOWNLOAD.md](DATA_DOWNLOAD.md).

**Full dataset (only if you need all of MIMIC-CXR-JPG):**

```bash
wget -r -N -c -np --user your_username --ask-password https://physionet.org/files/mimic-cxr-jpg/2.0.0/
```



## 🔧 Usage Example

Below is a demo script to load and link the knowledge graph with your local image data:

```python
import pandas as pd

kg_path = "MedMKG.csv"
mapping_path = "image_mapping.csv"

# Load CSVs
kg_df = pd.read_csv(kg_path)
mapping_df = pd.read_csv(mapping_path)

# Folder that contains physionet.org/files/mimic-cxr-jpg/...
# (the --out of download_mimic_subset.py, or the folder you ran wget in)
local_root = "/path/to/medmkg_data"

# Map image IDs to full paths
iid_to_path = {
    row["IID"]: f"{local_root}/{row['Image_Path']}"
    for _, row in mapping_df.iterrows()
}

# Merge image path info into KG
kg_df["Head_Path"] = kg_df["Head"].map(iid_to_path)
kg_df["Tail_Path"] = kg_df["Tail"].map(iid_to_path)

print(kg_df.head())


```

## Knowledge Graph Construction

The code that builds MedMKG from MIMIC-CXR is in [`kg_construction/`](kg_construction/): report de-duplication with MedCSP-CLIP + DBSCAN, two-stage concept extraction (MetaMap entity linking + LLM disambiguation and relation labelling), semantic-type filtering, Neighbor-aware Filtering (NaF), and UMLS concept-concept relations. See [kg_construction/README.md](kg_construction/README.md) for requirements and step-by-step commands.

## Benchmark Instruction

We cover codes for three downstream tasks detailed in our paper, including link prediction, knowledge-augmented visual question answering, and knowledge-augmented text-image retrieval. You may check the three folders and execute the following:

```bash
python main.py
```

after specifying your local paths of data files.

## Further Question on Data Access

In case there are any further questions regarding data access, please contact xcwang [AT] psu.edu.
