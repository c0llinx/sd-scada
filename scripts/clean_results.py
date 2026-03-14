# Copyright 2024 SD-SCADA Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Clean (delete) old SD-SCADA experiment results.

Removes all files and directories under ``data/results/``.  Requires the
``--confirm`` flag to prevent accidental deletion.

Usage::

    # Dry-run (shows what would be deleted):
    python scripts/clean_results.py

    # Actually delete:
    python scripts/clean_results.py --confirm
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _scan_results(results_dir: str) -> Tuple[List[str], List[str], int]:
    """Scan the results directory and return files, directories, and total size.

    Parameters
    ----------
    results_dir:
        Absolute path to the results directory.

    Returns
    -------
    Tuple[List[str], List[str], int]:
        ``(file_paths, dir_paths, total_size_bytes)``.
    """
    files: List[str] = []
    dirs: List[str] = []
    total_bytes = 0

    if not os.path.isdir(results_dir):
        return files, dirs, total_bytes

    for dirpath, dirnames, filenames in os.walk(results_dir, topdown=False):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                total_bytes += os.path.getsize(fpath)
            except OSError:
                pass
            files.append(fpath)
        for dname in dirnames:
            dirs.append(os.path.join(dirpath, dname))

    return files, dirs, total_bytes


def _format_size(size_bytes: int) -> str:
    """Format byte count as a human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI arguments and clean results directory."""
    parser = argparse.ArgumentParser(
        description="Remove old SD-SCADA experiment results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--results-dir", type=str, default="data/results",
        help="Path to the results directory to clean.",
    )
    parser.add_argument(
        "--confirm", action="store_true",
        help="Actually delete files. Without this flag, only a dry-run is performed.",
    )
    args = parser.parse_args()

    # Resolve to absolute path relative to project root
    if not os.path.isabs(args.results_dir):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        results_dir = os.path.join(project_root, args.results_dir)
    else:
        results_dir = args.results_dir

    results_dir = os.path.abspath(results_dir)

    print("=" * 60)
    print("SD-SCADA Results Cleaner")
    print("=" * 60)
    print(f"  Target directory: {results_dir}")

    if not os.path.isdir(results_dir):
        print(f"\n  Directory does not exist: {results_dir}")
        print("  Nothing to clean.")
        return

    # Scan contents
    files, dirs, total_bytes = _scan_results(results_dir)

    if not files and not dirs:
        print("\n  Directory is already empty. Nothing to clean.")
        return

    print(f"\n  Files found      : {len(files)}")
    print(f"  Directories found: {len(dirs)}")
    print(f"  Total size       : {_format_size(total_bytes)}")

    # Show file type breakdown
    extensions: dict = {}
    for fpath in files:
        _, ext = os.path.splitext(fpath)
        ext = ext.lower() if ext else "(no extension)"
        extensions[ext] = extensions.get(ext, 0) + 1

    print("\n  File types:")
    for ext, count in sorted(extensions.items(), key=lambda x: -x[1]):
        print(f"    {ext:<20} : {count}")

    # Show top-level subdirectories
    top_level = set()
    for d in dirs:
        rel = os.path.relpath(d, results_dir)
        top = rel.split(os.sep)[0]
        top_level.add(top)
    for f in files:
        rel = os.path.relpath(f, results_dir)
        parts = rel.split(os.sep)
        if len(parts) > 1:
            top_level.add(parts[0])

    if top_level:
        print("\n  Top-level contents:")
        for name in sorted(top_level):
            subpath = os.path.join(results_dir, name)
            if os.path.isdir(subpath):
                sub_files, _, sub_bytes = _scan_results(subpath)
                print(f"    {name}/ ({len(sub_files)} files, {_format_size(sub_bytes)})")
            else:
                print(f"    {name}")

    if not args.confirm:
        print("\n  DRY RUN: no files were deleted.")
        print("  To actually delete, re-run with --confirm")
        return

    # Confirm and delete
    print("\n  Deleting all contents ...")

    deleted_files = 0
    deleted_dirs = 0
    errors = 0

    for fpath in files:
        try:
            os.remove(fpath)
            deleted_files += 1
        except OSError as exc:
            print(f"    Error removing file {fpath}: {exc}")
            errors += 1

    # Remove directories (bottom-up order from os.walk with topdown=False)
    for dpath in dirs:
        try:
            if os.path.isdir(dpath) and not os.listdir(dpath):
                os.rmdir(dpath)
                deleted_dirs += 1
        except OSError as exc:
            print(f"    Error removing directory {dpath}: {exc}")
            errors += 1

    # Clean up any remaining empty directories
    for dirpath, dirnames, filenames in os.walk(results_dir, topdown=False):
        if dirpath == results_dir:
            continue
        try:
            if not os.listdir(dirpath):
                os.rmdir(dirpath)
                deleted_dirs += 1
        except OSError:
            pass

    print(f"\n  Deleted {deleted_files} files")
    print(f"  Deleted {deleted_dirs} directories")
    if errors:
        print(f"  Errors: {errors}")
    print(f"  Freed {_format_size(total_bytes)}")
    print("\n  Done.")


if __name__ == "__main__":
    main()
