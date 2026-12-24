"""Safely verify and extract the MOT17 dataset."""

import shutil
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

ARCHIVE_DIR = Path(r"D:\omni-track-data\archives")
DESTINATION = Path(r"D:\omni-track-data\datasets")

MAIN_ARCHIVE = ARCHIVE_DIR / "MOT17.zip"
LABEL_ARCHIVE = ARCHIVE_DIR / "MOT17Labels.zip"

EXPECTED_ROOT = DESTINATION / "MOT17"


def normalized_name(name: str, strip_root: bool = False) -> str:
    """Normalize archive paths for comparison."""

    path = PurePosixPath(name)

    parts = path.parts

    if strip_root and parts and parts[0] == "MOT17":
        parts = parts[1:]

    return "/".join(parts)


def compare_archives() -> None:
    """Compare the duplicate label archive with the main archive."""

    print("\nChecking archive overlap...")

    with ZipFile(MAIN_ARCHIVE) as main, ZipFile(LABEL_ARCHIVE) as labels:
        main_files = {
            normalized_name(item.filename, strip_root=True): item
            for item in main.infolist()
            if not item.is_dir()
        }

        label_files = {
            normalized_name(item.filename): item
            for item in labels.infolist()
            if not item.is_dir()
        }

        missing = set(label_files) - set(main_files)

        mismatched = []

        for name in set(label_files) & set(main_files):
            main_item = main_files[name]
            label_item = label_files[name]

            if (
                main_item.file_size != label_item.file_size
                or main_item.CRC != label_item.CRC
            ):
                mismatched.append(name)

        print("Matching paths:", len(set(label_files) & set(main_files)))
        print("Label-only paths:", len(missing))
        print("CRC/size mismatches:", len(mismatched))

        if missing or mismatched:
            raise RuntimeError(
                "Archives differ. Review their contents before proceeding."
            )

        print("Label archive is an exact CRC/size metadata match.")


def validate_archive_path(filename: str, root: Path) -> Path:
    """Prevent unsafe paths and archive extraction outside the destination."""

    relative = PurePosixPath(filename)

    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not relative.parts
        or relative.parts[0] != "MOT17"
        or ":" in relative.parts[0]
    ):
        raise ValueError(f"Unsafe archive path: {filename}")

    destination = (root / Path(*relative.parts)).resolve()
    root = root.resolve()

    if not destination.is_relative_to(root):
        raise ValueError(f"Unsafe extraction destination: {filename}")

    return destination


def main() -> None:
    """Verify and extract MOT17.zip."""

    if not MAIN_ARCHIVE.is_file():
        raise FileNotFoundError(MAIN_ARCHIVE)

    if not LABEL_ARCHIVE.is_file():
        raise FileNotFoundError(LABEL_ARCHIVE)

    DESTINATION.mkdir(parents=True, exist_ok=True)

    if EXPECTED_ROOT.exists() and any(EXPECTED_ROOT.iterdir()):
        raise RuntimeError(
            f"Destination is not empty: {EXPECTED_ROOT}\n"
            "Inspect existing files before extraction."
        )

    # Verify duplicate archive entries.
    compare_archives()

    with ZipFile(MAIN_ARCHIVE) as archive:

        files = [
            item
            for item in archive.infolist()
            if not item.is_dir()
        ]

        total_size = sum(item.file_size for item in files)

        free_space = shutil.disk_usage(DESTINATION).free

        required_space = int(total_size * 1.20)

        print("\nDataset extraction plan")
        print("-----------------------")
        print("Files:", len(files))
        print("Uncompressed GB:", round(total_size / 1e9, 3))
        print("Free GB:", round(free_space / 1e9, 3))

        if free_space < required_space:
            raise RuntimeError("Insufficient disk space.")

        # Validate paths before touching the destination.
        destinations = [
            validate_archive_path(item.filename, DESTINATION)
            for item in files
        ]

        if len(set(destinations)) != len(destinations):
            raise RuntimeError("Duplicate extraction destinations found.")

        # Verify compressed data and CRC values.
        print("\nVerifying archive integrity...")

        corrupted = archive.testzip()

        if corrupted:
            raise BadZipFile(f"Corrupt archive member: {corrupted}")

        print("CRC validation successful.")

        # Extract files with progress reporting.
        print("\nExtracting MOT17...")

        for index, (item, target) in enumerate(
            zip(files, destinations, strict=True),
            start=1,
        ):
            target.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with archive.open(item) as source:
                with target.open("wb") as output:
                    shutil.copyfileobj(
                        source,
                        output,
                        length=1024 * 1024,
                    )

            if index % 3000 == 0 or index == len(files):
                print(f"Extracted {index}/{len(files)} files")

    print("\nMOT17 extraction successful.")
    print("Dataset location:", EXPECTED_ROOT)


if __name__ == "__main__":
    main()