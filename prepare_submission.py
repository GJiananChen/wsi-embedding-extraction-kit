"""Package embeddings for sending: keep only features + coords, strip local paths, add checksums.

    python prepare_submission.py /path/to/output /path/to/submission_folder [--metadata metadata.csv]

Trident stores the slide filename and your local folder path as HDF5 attributes. This script
rewrites each file with only what the classifier needs:
    features (N x 1536 float32), coords (N x 2 int64),
    attrs: patch_size, patch_size_level0, target_magnification, level0_magnification, overlap.
Slide filenames are kept as given, so rename slides to pseudonymised IDs BEFORE extraction.
"""
import argparse
import hashlib
import shutil
from pathlib import Path

import h5py
import pandas as pd

KEEP_ATTRS = ['patch_size', 'patch_size_level0', 'target_magnification',
              'level0_magnification', 'overlap']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('job_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--metadata', help='filled-in metadata_template.csv (copied into the package)')
    args = ap.parse_args()

    src = Path(args.job_dir) / '20x_512px_0px_overlap'
    out = Path(args.out_dir)
    rows = []
    for enc in ['uni_v2', 'hoptimus0']:
        (out / f'features_{enc}').mkdir(parents=True, exist_ok=True)
        for f in sorted((src / f'features_{enc}').glob('*.h5')):
            dst = out / f'features_{enc}' / f.name
            with h5py.File(f) as a, h5py.File(dst, 'w') as b:
                b.create_dataset('features', data=a['features'][:])
                b.create_dataset('coords', data=a['coords'][:])
                for k in KEEP_ATTRS:
                    if k in a['coords'].attrs:
                        b['coords'].attrs[k] = a['coords'].attrs[k]
                n = len(a['features'])
            rows.append({'encoder': enc, 'slide_id': f.stem, 'n_patches': n,
                         'file': f'features_{enc}/{f.name}', 'sha256': sha256(dst)})

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / 'manifest.csv', index=False)
    if args.metadata:
        meta = pd.read_csv(args.metadata)
        missing = set(manifest.slide_id) - set(meta.slide_id.astype(str))
        if missing:
            print(f'WARNING: {len(missing)} slides have embeddings but no metadata row, e.g. {sorted(missing)[:5]}')
        shutil.copy(args.metadata, out / 'metadata.csv')

    per_enc = manifest.groupby('encoder').slide_id.nunique().to_dict()
    print(f'Packaged {per_enc} slides into {out}')
    only_one = set(manifest[manifest.encoder == 'uni_v2'].slide_id) ^ set(manifest[manifest.encoder == 'hoptimus0'].slide_id)
    if only_one:
        print(f'NOTE: {len(only_one)} slides have only one of the two encoders, e.g. {sorted(only_one)[:5]}')


if __name__ == '__main__':
    main()
