"""Inspect MOT17 archives without extracting their contents."""

from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile

ARCHIVE_DIR = Path(r"D:\omni-track-data\archives")

ARCHIVES = [
    ARCHIVE_DIR / "MOT17.zip",
    ARCHIVE_DIR / "MOT17Labels.zip",
]


def inspect_archive(path: Path) -> None:
    print(f"\n{'=' * 70}")
    print(f"ARCHIVE: {path.name}")
    print("=" * 70)

    if not path.is_file():
        print("ERROR: Archive not found.")
        return

    try:
        with ZipFile(path) as archive:
            members = [
                item
                for item in archive.infolist()
                if not item.is_dir()
            ]

            roots = Counter(
                item.filename.split("/")[0]
                for item in members
                if item.filename
            )

            total_size = sum(item.file_size for item in members)

            print("Files:", len(members))
            print("Uncompressed size (GB):", round(total_size / 1e9, 3))
            print("Top-level folders:")

            for folder, count in roots.most_common():
                print(f"  {folder}: {count} files")

            print("\nImportant annotation/metadata files:")

            important = [
                item.filename
                for item in members
                if (
                    item.filename.endswith("seqinfo.ini")
                    or item.filename.endswith("gt/gt.txt")
                    or item.filename.endswith("/gt.txt")
                )
            ]

            for filename in important[:30]:
                print(" ", filename)

            print("\nFirst 15 archive entries:")

            for item in members[:15]:
                print(" ", item.filename)

            if not members:
                print("WARNING: Archive contains no files.")

    except BadZipFile:
        print("ERROR: Invalid or corrupted ZIP archive.")


def main() -> None:
    for archive in ARCHIVES:
        inspect_archive(archive)


if __name__ == "__main__":
    main()