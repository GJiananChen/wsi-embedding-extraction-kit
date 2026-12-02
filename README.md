# WSI embedding extraction kit: UNI_v2 and H-optimus-0

This kit lets you run our whole-slide image (WSI) feature extraction on your own slides, so you can
send us **embeddings only** for external validation of our classifier. Your slide images stay
with you, and our classifier stays with us.

**What you send us:**
- One HDF5 file per slide per model. Each file holds a matrix of numbers (one 1,536-length vector
  per 512 × 512 px tissue patch at 20x) and each patch's position on the slide.
- A metadata spreadsheet with the diagnosis and basic case information.

**What you get back:** per-slide predictions (top-k diagnoses with probabilities) and a summary of
performance on your cohort.

The procedure below reproduces our pipeline exactly. Please don't change any setting marked
**fixed**: the classifier was trained on embeddings made this way, and embeddings made any other
way are not comparable.

---

## Contents of this kit

| File | Purpose |
|---|---|
| `README.md` | These instructions |
| `setup.sh`, `requirements.txt` | One-step installer with the exact package versions we use |
| `run_extraction.sh` | Runs tissue segmentation, patching and both encoders with our settings |
| `verify_reference.py` | Checks your installation reproduces our embeddings on a public test slide |
| `prepare_submission.py` | Strips local paths and filenames from the files and writes a checksum manifest |
| `metadata_template.csv` | Columns we need for each slide (one example row, please delete it) |
| `reference/wsi/CMU-1-Small-Region.svs` | Public OpenSlide test slide (1.9 MB, Aperio, 20x), downloaded in step 4, not stored here |
| `reference/expected/*.h5` | Our embeddings of that slide, for comparison |

---

## 1. Requirements

### Hardware

| | Minimum |
|---|---|
| GPU | NVIDIA, **12 GB VRAM**, Ampere generation or newer (RTX 30xx/40xx, A-series, L4/L40, A100, H100) |
| CUDA driver | Supports CUDA 12.x (we use 12.6) |
| CPU RAM | 32 GB |
| Disk | Your slides, plus about 40 MB per slide for outputs (both models), plus 8 GB for model weights |
| OS | Linux (Ubuntu 20.04+). Windows with WSL2 also works. |

**GPU memory we measured** (peak, NVIDIA L40S):

| Model | Parameters | Precision | Batch 64 | Batch 256 | Speed at batch 256 |
|---|---|---|---|---|---|
| UNI_v2 (`MahmoodLab/UNI2-h`) | 681 M | bfloat16 | 5.2 GB | 8.6 GB | ~310 patches/s |
| H-optimus-0 (`bioptimus/H-optimus-0`) | 1.1 B | float16 | 8.0 GB | 11.3 GB | ~176 patches/s |

- **On a 16 GB or larger card**, use batch size 256 (the default).
- **On a 12 GB card**, use batch 64. Batch size only affects speed and memory: we checked that
  embeddings from batch 4 and batch 256 agree to a cosine similarity above 0.9999.
- **Older GPUs** (V100, T4, RTX 20xx and earlier) lack native bfloat16 support, which UNI_v2 uses.
  They may run very slowly or fail. Please use an Ampere-or-newer GPU.
- **Time per slide:** a typical resection slide (3,000–10,000 tissue patches) takes about 1–2
  minutes per model, plus about 30–60 s of tissue segmentation.

### Software (versions we use)

| Package | Version |
|---|---|
| Python | 3.10 |
| Trident (Mahmood Lab) | commit `2c071412fab6d399cc21502050ecf43bae4faec3` (9 June 2025) |
| PyTorch / torchvision | 2.7.1 / 0.22.1 (CUDA 12.6 build) |
| timm | 0.9.16 |
| openslide-python / openslide-bin | 1.4.2 / 4.0.0.8 |
| huggingface-hub | 0.33.0 |
| h5py | 3.14.0 |

---

## 2. Request access to the models on Hugging Face

Both models are free for research use, but the weights are **gated**: you must be signed in and
accept each model's terms before you can download them. Do this first, because approval for UNI2-h
can take from a few hours to a few days.

1. **Create a Hugging Face account** at <https://huggingface.co/join>.
   **Use your institutional email address**: UNI2-h requests from personal addresses (Gmail
   etc.) are usually rejected.
2. **UNI2-h (UNI_v2):** go to <https://huggingface.co/MahmoodLab/UNI2-h>, sign in, and complete the
   access form. Give your full name, institution, and your intended use (for example, *academic
   external validation of a histopathology classifier*).
   - Licence: CC-BY-NC-ND 4.0, which means non-commercial, academic research only.
   - The request is reviewed by the Mahmood Lab. Wait for the confirmation email, or for the model
     page to show that you have been granted access.
3. **H-optimus-0:** go to <https://huggingface.co/bioptimus/H-optimus-0>, sign in, and accept the
   terms (you agree to share your contact details).
   - Licence: Apache 2.0.
   - Access is normally granted immediately.
4. **Tissue segmentation model:** `MahmoodLab/hest-tissue-seg` is public and downloads
   automatically. You don't need to do anything.
5. **Create an access token:** at <https://huggingface.co/settings/tokens>, choose
   *Create new token* → type **Read** → copy the token.
6. **Log in on the machine that will run the extraction.** Do this after installing (section 3),
   inside the new environment: `conda activate wsi-embed`, then `huggingface-cli login` and paste
   the token.

To check that the downloaded weights are identical to ours, compare their SHA-256 checksums
(shown on each model's *Files* tab):

| File | SHA-256 |
|---|---|
| `MahmoodLab/UNI2-h/pytorch_model.bin` (2.73 GB) | `6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e` |
| `bioptimus/H-optimus-0/pytorch_model.bin` (4.54 GB) | `bf47b8467403079798661601b6ab06533be789da48d3f8b510aaefe2fbc55cd3` |

---

## 3. Install

You need **conda**. If you don't have it, install Miniconda first:
<https://www.anaconda.com/docs/getting-started/miniconda/install> (no administrator rights needed).

```bash
git clone https://github.com/GJiananChen/wsi-embedding-extraction-kit.git
cd wsi-embedding-extraction-kit
./setup.sh
```

No `git`? Use GitHub's green **Code → Download ZIP** button, unzip it, and run `./setup.sh`
inside the folder.

`setup.sh` takes about 5–10 minutes and downloads about 3 GB. It:
- creates a conda environment called `wsi-embed` with Python 3.10;
- installs PyTorch 2.7.1 (CUDA 12.6) and every other package at the exact versions in
  `requirements.txt`;
- downloads Trident at the pinned commit into `./trident`.

It finishes by printing your GPU and whether it supports bfloat16. Then log in to Hugging Face in
the new environment (step 6 of section 2):

```bash
conda activate wsi-embed
huggingface-cli login        # paste your Read token
```

Re-running `setup.sh` is safe; it reuses what is already installed.

**Installing by hand instead:** create a Python 3.10 environment, then run
`pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126`
and `pip install -r requirements.txt`. Clone <https://github.com/mahmoodlab/trident> into
`./trident`, check out commit `2c071412fab6d399cc21502050ecf43bae4faec3`, and run
`pip install --no-deps -e ./trident`.

**No internet on the extraction machine:** download the two `pytorch_model.bin` files elsewhere
and put their paths in `trident/trident/patch_encoder_models/local_ckpts.json` under `uni_v2` and
`hoptimus0`.

---

## 4. Check your installation against our reference slide

```bash
conda activate wsi-embed
cd wsi-embedding-extraction-kit

# download the public OpenSlide test slide and check it is the expected file
mkdir -p reference/wsi
curl -L -o reference/wsi/CMU-1-Small-Region.svs \
    https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1-Small-Region.svs
echo "ed92d5a9f2e86df67640d6f92ce3e231419ce127131697fbbce42ad5e002c8a7  reference/wsi/CMU-1-Small-Region.svs" | sha256sum -c

./run_extraction.sh reference/wsi reference_run 0
python verify_reference.py reference_run
```

Expected output:
```
[PASS] uni_v2: 18 patches, shape (18, 1536), min cosine similarity to reference 1.00000
[PASS] hoptimus0: 18 patches, shape (18, 1536), min cosine similarity to reference 1.00000
Setup matches the reference.
```

The check passes if the patch grid is identical and every patch's embedding has a cosine
similarity of at least 0.995 to ours. Small differences in the last decimal places between GPU
models are normal. If it fails, please send us the output before processing your cohort.

---

## 5. Prepare your slides

- **Use H&E slides only.** One or more slides per case is fine.
- **Pseudonymise filenames before extraction.** Trident uses the filename as the slide ID, and
  that ID appears in every output. Rename (or copy) each slide to a code such as
  `SITE-0001-A1.svs`, and keep the key linking codes to patients at your site.
- **Put all slides in one flat folder,** with no sub-folders.
- **Supported formats:** anything OpenSlide reads, including `.svs`, `.ndpi`, `.tif`/`.tiff`,
  `.mrxs`, `.scn`, `.bif` and DICOM.
- **The scan resolution (microns per pixel, MPP) must be readable**, because Trident uses it to
  resample to 20x. It is stored automatically by most scanners.
  - If a slide fails with an MPP error, process it from a CSV list with columns `wsi,mpp`:
    `--custom_list_of_wsis list.csv`.
  - Slides scanned at 20x and at 40x are both fine.
- **Check that the slides open.** Corrupt or partially copied files are the most common cause of
  failures. `--skip_errors` lets the run continue past them, and failures are listed in
  `<output>/_logs_*.txt`.

---

## 6. Run the extraction

```bash
conda activate wsi-embed
./run_extraction.sh /path/to/slides /path/to/output 0 256
#                                         slides folder    output folder  GPU batch
```

This runs, for each slide:

| Step | Setting | Fixed? |
|---|---|---|
| Tissue segmentation | HEST segmenter (Trident default), confidence 0.5, at 10x; holes inside tissue kept as tissue; no artefact or pen-mark removal | **fixed** (Trident defaults; do not add `--remove_holes`, `--remove_artifacts` or `--remove_penmarks`) |
| Patching | 512 × 512 px at **20x**, no overlap, every patch touching tissue kept (`min_tissue_proportion 0`) | **fixed** |
| UNI_v2 | Each patch resized to 224 × 224, ImageNet normalisation, bfloat16 → 1,536-dim vector | **fixed** |
| H-optimus-0 | Each patch resized to 224 × 224, H-optimus normalisation, float16 → 1,536-dim vector | **fixed** |
| Batch size, GPU index | Any value that fits your GPU | free |

UNI_v2 runs first. H-optimus-0 then reuses the same segmentation and patch grid, so the two
models' files for a slide have identical patch coordinates. Re-running the command is safe:
finished slides are skipped.

**Outputs** in `/path/to/output/`:
```
20x_512px_0px_overlap/features_uni_v2/<slide>.h5      <- send
20x_512px_0px_overlap/features_hoptimus0/<slide>.h5   <- send
20x_512px_0px_overlap/patches/                        (patch coordinates; not needed)
thumbnails/, contours/                                (images of your slides; keep these at your site)
```

The `thumbnails/` and `contours/` folders contain low-resolution images of your slides, overlaid
with the detected tissue outline. They are useful for your own quality control: please look
through `contours/` to confirm the tissue was detected correctly. **Don't send them** unless we
have agreed otherwise.

---

## 7. Fill in the metadata

Copy `metadata_template.csv`. Add one row per slide, delete the example row, and use `slide_id`
values that match the `.h5` filenames.

| Column | Notes |
|---|---|
| `slide_id`, `case_id` | Your pseudonymised codes. Slides from the same case share a `case_id`. |
| `diagnosis_local` | Final diagnosis as reported |
| `diagnosis_confirmed_by` | `morphology`, `IHC`, `molecular`, or `expert review` |
| `ihc_summary`, `molecular_summary` | Key results (for example `STAT6+`, `NAB2::STAT6`) |
| `sample_type` | `biopsy` / `resection` |
| `tissue`, `primary_site` | Soft tissue or bone, and anatomical site |
| `primary_or_recurrence_or_met`, `pre_or_post_treatment` | |
| `sex`, `age_band` | Age in 10-year bands is enough |
| `scanner_model`, `scan_magnification`, `stain_lab` | Lets us analyse scanner and stain effects |

Leave any field blank if it is unknown.

---

## 8. Package and send

```bash
python prepare_submission.py /path/to/output /path/to/submission --metadata my_metadata.csv
```

This writes `/path/to/submission/` containing:
- `features_uni_v2/*.h5` and `features_hoptimus0/*.h5`, each holding only `features`
  (N × 1536, float32) and `coords` (N × 2). Trident's stored filename and local folder path
  attributes are removed.
- `metadata.csv`
- `manifest.csv`, with the patch count and SHA-256 checksum of every file.

**Size:** about 6 MB per 1,000 patches per model; a typical slide is 15–20 MB per model.
Please send the folder by a secure transfer method we agree on.

**Data governance:**
- Embeddings and patch coordinates are derived data, not images.
- Please confirm with your information governance or ethics office what approvals are needed to
  share pseudonymised derived data for research.
- We are happy to put a data transfer agreement in place.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Failed to download UNI v2 model, make sure that you were granted access` | Access not yet approved, or not logged in. Check the model page shows access granted, then run `huggingface-cli whoami`. |
| `CUDA out of memory` | Lower the batch size (4th argument), for example to 64 or 32 |
| `OpenSlideError: Not a JPEG file` on large `.svs` files | A known OpenSlide 4.0 issue with some Aperio BigTIFF files over 4 GB, or a corrupt copy. Re-copy the file; if it persists, send us the slide ID and we will advise. |
| Slide skipped with an MPP / magnification error | Provide the MPP in a CSV list (see section 5) |
| `verify_reference.py` reports a different patch count | A segmentation or patching setting was changed, or the wrong Trident commit is installed |
| `conda: command not found` when running `setup.sh` | Install Miniconda (section 3), open a new terminal, and run `./setup.sh` again |
| `setup.sh` warns that PyTorch cannot see a GPU | Check `nvidia-smi` works; the NVIDIA driver must support CUDA 12.x |

For questions, please contact the study team that shared this kit with you.
