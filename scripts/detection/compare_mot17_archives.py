"""Compare MOT17 video and label archive contents."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(r"D:\omni-track-data\archives")

MAIN = ROOT / "MOT17.zip"
LABELS = ROOT / "MOT17Labels.zip"


def read_entries(path: Path, strip_root: bool = False) -> dict:
    entries = {}

    with ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue

            name = item.filename.replace("\\", "/")
            parts = name.split("/")

            if strip_root and parts[0] == "MOT17":
                name = "/".join(parts[1:])

            entries[name] = item.file_size

    return entries


def inspect(name: str, entries: dict) -> None:
    print(f"\n{name}")
    print("-" * 65)

    counts = Counter(
        Path(filename).name
        for filename in entries
    )

    print("Total files:", len(entries))
    print("\nFile types:")

    for filename, count in counts.most_common(15):
        print(f"  {filename}: {count}")

    print("\nGround-truth files:")

    for filename in sorted(entries):
        if filename.endswith("gt/gt.txt"):
            print(" ", filename)

    print("\nSequence metadata files:")

    for filename in sorted(entries):
        if filename.endswith("seqinfo.ini"):
            print(" ", filename)


def main() -> None:
    main_entries = read_entries(MAIN, strip_root=True)
    label_entries = read_entries(LABELS)

    inspect("MAIN ARCHIVE", main_entries)
    inspect("LABEL ARCHIVE", label_entries)

    common = set(main_entries) & set(label_entries)
    labels_only = set(label_entries) - set(main_entries)

    size_mismatches = [
        name
        for name in common
        if main_entries[name] != label_entries[name]
    ]

    print("\n" + "=" * 65)
    print("ARCHIVE COMPARISON")
    print("=" * 65)

    print("Overlapping paths:", len(common))
    print("Label-only paths:", len(labels_only))
    print("Different file sizes:", len(size_mismatches))

    print("\nLabel-only entries:")

    for filename in sorted(labels_only):
        print(" ", filename)

    print("\nFiles with different sizes:")

    for filename in sorted(size_mismatches):
        print(" ", filename)


if __name__ == "__main__":
    main()