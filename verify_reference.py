"""Check that your Trident installation reproduces our embeddings on a public reference slide.

Run run_extraction.sh on reference/wsi/CMU-1-Small-Region.svs first, then:
    python verify_reference.py /path/to/that/output
"""
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
MIN_COSINE = 0.995  # we see >= 0.9999 across GPUs and batch sizes


def main(job_dir):
    feats = Path(job_dir) / '20x_512px_0px_overlap'
    ok = True
    for enc in ['uni_v2', 'hoptimus0']:
        mine = feats / f'features_{enc}' / 'CMU-1-Small-Region.h5'
        ref = HERE / 'reference' / 'expected' / f'CMU-1-Small-Region_{enc}.h5'
        if not mine.exists():
            print(f'[FAIL] {enc}: {mine} not found')
            ok = False
            continue
        with h5py.File(mine) as a, h5py.File(ref) as b:
            ca, cb = a['coords'][:], b['coords'][:]
            fa, fb = a['features'][:], b['features'][:]
        if not np.array_equal(ca, cb):
            print(f'[FAIL] {enc}: patch grid differs ({len(ca)} vs {len(cb)} patches) - '
                  'check --mag 20 --patch_size 512 and the default segmenter')
            ok = False
            continue
        cos = (fa * fb).sum(1) / (np.linalg.norm(fa, axis=1) * np.linalg.norm(fb, axis=1))
        status = 'PASS' if cos.min() >= MIN_COSINE else 'FAIL'
        ok &= status == 'PASS'
        print(f'[{status}] {enc}: {len(fa)} patches, shape {fa.shape}, '
              f'min cosine similarity to reference {cos.min():.5f}')
    print('\nSetup matches the reference.' if ok else '\nSetup does NOT match - please send us this output.')
    return 0 if ok else 1


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
