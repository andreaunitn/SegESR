"""
Downloads only some files of a public Google Drive folder (gdown, one-step environment): those whose path inside the
folder starts with one of the given prefixes. For folders that mix weights with large test sets (TSD-SR, TinySR).
    python reproduce/gdrive_pick.py <folder url> <output dir> <prefix> [<prefix> ...]
Files already present are kept. Lists what it downloads; stops if no file matches a prefix.
"""

import os
import sys

import gdown


def main():
    url, out_dir, prefixes = sys.argv[1], sys.argv[2], sys.argv[3:]
    files = gdown.download_folder(url, skip_download=True, quiet=True, remaining_ok=True)
    for prefix in prefixes:
        chosen = [f for f in files if f.path.startswith(prefix)]
        if not chosen:
            raise SystemExit(f"No file under {prefix} in {url}; the folder has e.g. {[f.path for f in files[:10]]}")
        for f in chosen:
            target = os.path.join(out_dir, f.path)
            if os.path.exists(target) and os.path.getsize(target) > 0:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            print(f"{f.path}", flush=True)
            gdown.download(id=f.id, output=target, quiet=True)


if __name__ == "__main__":
    main()
