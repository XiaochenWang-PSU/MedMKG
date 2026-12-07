# Downloading the MedMKG images (without the full 570 GB MIMIC-CXR-JPG)

MedMKG links clinical concepts to chest X-rays from
[MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.0.0/).
Under the PhysioNet data use agreement we cannot redistribute those images, so this
repository ships only the index (`image_mapping.csv`) and the triplets (`MedMKG.csv`).

You do **not** need to download all of MIMIC-CXR-JPG. The script
[`scripts/download_mimic_subset.py`](scripts/download_mimic_subset.py) reads
`image_mapping.csv` and downloads only the images MedMKG uses. It fetches them
directly from PhysioNet with **your own** credentialed account.

| What you download | Images | Size |
|---|---:|---:|
| Full MIMIC-CXR-JPG | 377,110 | ~570 GB |
| `--subset all` (default): every image in `image_mapping.csv` | 22,671 | ~38.0 GB |
| `--subset kg`: only images that appear in `MedMKG.csv` triplets | 4,868 | ~8.1 GB |

The sizes were measured on a local copy of MIMIC-CXR-JPG 2.0.0. If you are unsure,
use `--subset all`: `image_mapping.csv` covers 22,671 images (one per study), and
4,868 of them appear as heads or tails in `MedMKG.csv`.

---

## 1. Before you start: get access on PhysioNet

You need these once. Approval usually takes a few days to a few weeks.

1. **Create a PhysioNet account** at <https://physionet.org/register/>.
2. **Become a credentialed user.** In your PhysioNet profile, open the
   *Credentialing* tab and submit an application.
3. **Complete the required CITI training** ("Data or Specimens Only Research") and
   upload the completion report in the *Training* tab of your profile.
4. **Sign the data use agreement for MIMIC-CXR-JPG.** Open the
   [project page](https://physionet.org/content/mimic-cxr-jpg/2.0.0/), scroll to
   *Files*, and sign the agreement.

To check that you have access, log in and open
<https://physionet.org/files/mimic-cxr-jpg/2.0.0/>. If you see a file listing,
you are ready.

> **Which version?** `image_mapping.csv` uses MIMIC-CXR-JPG **2.0.0** paths, which
> is the version used in our paper, so the script downloads from 2.0.0 by default.
> PhysioNet keeps older versions available to credentialed users.

**What else you need**

- Python 3.8 or newer. The default method uses only the standard library, so no
  `pip install` is needed.
- About 40 GB of free disk space for `--subset all`, or about 9 GB for `--subset kg`.
- A stable connection. A long download is easiest to run on a server inside `tmux`
  or `screen`.

---

## 2. Option A (recommended): the download script over HTTPS

Run all commands from the root of this repository.

### Step 1: test with five images

```bash
python scripts/download_mimic_subset.py \
    --user YOUR_PHYSIONET_USERNAME \
    --out /path/to/medmkg_data \
    --limit 5
```

On Windows PowerShell, put the command on one line or use a backtick (`` ` ``) for
line breaks:

```powershell
python scripts/download_mimic_subset.py --user YOUR_PHYSIONET_USERNAME --out D:\medmkg_data --limit 5
```

The script asks for your PhysioNet password. It does not store the password or
print it, and only sends it to `physionet.org`. If the five images arrive, your
access works. If you see `HTTP 401` or `HTTP 403`, see
[Troubleshooting](#6-troubleshooting).

### Step 2: download everything

```bash
python scripts/download_mimic_subset.py \
    --user YOUR_PHYSIONET_USERNAME \
    --out /path/to/medmkg_data
```

Add `--subset kg` if you only need the images that appear in the triplets.

The script prints its progress every 10 seconds: files done, GB downloaded, speed
and an estimated time left.

**On a remote server**, run it inside `tmux` so it survives a dropped SSH
connection:

```bash
tmux new -s medmkg
python scripts/download_mimic_subset.py --user YOUR_PHYSIONET_USERNAME --out /path/to/medmkg_data
# Detach with Ctrl-b then d, and reattach later with: tmux attach -t medmkg
```

For a fully unattended run you can supply the password through an environment
variable. Typing it with `read -s` keeps it out of your shell history:

```bash
read -rs PHYSIONET_PASSWORD && export PHYSIONET_PASSWORD
nohup python scripts/download_mimic_subset.py --user YOUR_PHYSIONET_USERNAME \
    --out /path/to/medmkg_data > download.log 2>&1 &
```

### Step 3: resume if interrupted

Run **the same command again**. The script keeps finished files and only fetches
what is missing. Files that are still being written are saved as `*.part` and only
renamed once complete, so an interrupted download never leaves a broken `.jpg`.

Files that failed after all retries are listed in
`<out>/medmkg_download_failed.txt`. Running the command again retries them.

### Step 4: verify

```bash
python scripts/download_mimic_subset.py --method verify --out /path/to/medmkg_data
```

You should see `22671/22671 images present and complete` (or `4868/4868` with
`--subset kg`). The check confirms that every file exists and is a complete JPEG.

### Useful options

| Option | Meaning |
|---|---|
| `--subset all` / `kg` | Every image in `image_mapping.csv` (default), or only images used in `MedMKG.csv` triplets |
| `--out DIR` | Download root. Images are saved at `DIR/<Image_Path>`, i.e. `DIR/physionet.org/files/mimic-cxr-jpg/2.0.0/files/pXX/...` |
| `--workers N` | Parallel downloads (default 4). PhysioNet is a shared, free service, so please do not set this high. |
| `--limit N` | Only process the first N images (for testing) |
| `--retries N` | Retries per file for network errors and server busy responses (default 5) |
| `--version V` | Download from another MIMIC-CXR-JPG version. Files are still saved under the 2.0.0 paths so the code keeps working. |
| `--method list` | Only write file lists (see Option B) |
| `--method verify` | Check the files on disk |

Run `python scripts/download_mimic_subset.py --help` for everything else.

---

## 3. Option B: plain `wget` with a file list

If you prefer PhysioNet's own `wget` workflow (Linux/macOS), first write the list of
files MedMKG needs:

```bash
python scripts/download_mimic_subset.py --method list --out /path/to/medmkg_data
# add --subset kg for the smaller set
```

This creates three lists in `--out`:

- `medmkg_all_files.txt`: paths inside the dataset (`files/p10/p10724828/...jpg`)
- `medmkg_all_urls.txt`: full HTTPS URLs
- `medmkg_all_gcs.txt`: `gs://` URIs, for Option C

Then download with the same `wget` flags PhysioNet documents. Run this **inside the
`--out` directory**:

```bash
cd /path/to/medmkg_data
wget -r -N -c -np --user YOUR_PHYSIONET_USERNAME --ask-password \
    -i medmkg_all_files.txt \
    --base=https://physionet.org/files/mimic-cxr-jpg/2.0.0/
```

`wget -r` saves files under `physionet.org/files/mimic-cxr-jpg/2.0.0/files/...`,
which is exactly the layout `image_mapping.csv` expects. `-c` and `-N` let you
re-run the command to resume. Afterwards, run the `verify` command from Option A.

---

## 4. Option C: Google Cloud Storage (requester pays)

PhysioNet also offers some credentialed datasets on Google Cloud. Use this option
only if the *Files* section of the MIMIC-CXR-JPG project page offers Google Cloud
Storage access to you. It can be faster if you already work on Google Cloud.
**Download charges are billed to your own Google Cloud project**, so check Google's
current network egress pricing for about 38 GB.

1. In your PhysioNet profile, open *Cloud* and link the Google account you will use.
2. On the MIMIC-CXR-JPG project page, under *Files*, request Google Cloud Storage
   access. Once access is granted, the page shows the bucket name.
3. Install the Google Cloud CLI, then log in and install the client library:
   ```bash
   gcloud auth application-default login
   pip install google-cloud-storage
   ```
4. Run the script with your billing project:
   ```bash
   python scripts/download_mimic_subset.py --method gcs \
       --gcp-project YOUR_GCP_PROJECT_ID \
       --gcs-bucket BUCKET_NAME_SHOWN_ON_PHYSIONET \
       --out /path/to/medmkg_data
   ```
   Without `--gcs-bucket`, the script uses `mimic-cxr-jpg-<version>.physionet.org`.
   Always check this against the name shown on the project page. If the bucket only
   exists for a newer version, add `--version 2.1.0`. Files are still saved under the
   2.0.0 paths.

The script keeps the directory layout. `gsutil cp -I` would flatten all images into
one folder, which does not match `image_mapping.csv`.

---

## 5. Using the images with MedMKG

`--out` is your `local_root`:

```python
local_root = "/path/to/medmkg_data"
iid_to_path = {
    row["IID"]: f"{local_root}/{row['Image_Path']}"
    for _, row in mapping_df.iterrows()
}
```

**For the benchmark scripts** (`link_prediction/`, `multimodal_qa/`,
`multimodal_retrieval/`): they open `Image_Path` as a path relative to the current
working directory. Either run them from your `--out` directory, or link the
downloaded `physionet.org` folder into the folder you run from:

```bash
# Linux/macOS, run inside e.g. multimodal_qa/
ln -s /path/to/medmkg_data/physionet.org physionet.org
```

```powershell
# Windows (Developer Mode or an administrator shell), inside e.g. multimodal_qa\
New-Item -ItemType SymbolicLink -Path physionet.org -Target D:\medmkg_data\physionet.org
```

**Not covered by this subset:** the optional MIMIC-CXR setting of the retrieval
benchmark (`MIMICDataset`, commented out in `multimodal_retrieval/main.py`) samples
10,000 *other* studies from the full MIMIC-CXR-JPG and needs the free-text reports
from [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.0.0/). It requires the
full datasets. The default retrieval setting uses OpenI and is not affected.

---

## 6. Troubleshooting

| Message | Cause and fix |
|---|---|
| `HTTP 401` | Wrong PhysioNet username or password. Use your PhysioNet username, not your email address. The script stops after the first refusal and does not keep retrying. |
| `HTTP 403` | Your account cannot access MIMIC-CXR-JPG yet. Finish credentialing and training, and sign the data use agreement on the project page (Section 1). |
| `not found` for some files | Check that you are downloading from 2.0.0 (the default). If you set `--version`, try without it. |
| `not a complete JPEG (an HTML error or login page?)` | The server returned a web page instead of an image. This is usually temporary; re-run the command. |
| Slow, or many retries | PhysioNet is shared. Lower `--workers` (e.g. 2), try off-peak hours, or use Option C. |
| `Warning: about N GB may be needed` | Free up disk space or choose another `--out`. |
| Interrupted (Ctrl-C, lost connection) | Re-run the same command; finished files are kept. |

---

## 7. Data use reminders

By downloading MIMIC-CXR-JPG you agreed to PhysioNet's data use agreement. In short:

- **Do not share the images**, or derived copies of them, with anyone. Every user
  needs their own credentialed access. This is why we distribute only the index and
  this script.
- **Do not try to identify any individual.**
- **Do not send the data to online services that may store it**, such as public
  chatbots or LLM APIs without zero data retention. See PhysioNet's guidance on
  [responsible use of MIMIC data with LLMs](https://physionet.org/news/post/llm-responsible-use/).
- If you publish work that uses the data, make your code available.

Questions about data access: xcwang [AT] psu.edu.
