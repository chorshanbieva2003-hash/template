"""
Step 1 - Inventory of the Scenic templates.
"""

import argparse
import csv
import hashlib
import re
import statistics
import sys
import zipfile
from pathlib import Path


# Default path to the folder (or ZIP archive) containing the Scenic templates
DATA_DIR = Path(r"C:\Users\chors\Desktop\template\scenarios\data")

# Output CSV file
OUTPUT_FILE = Path("inventory.csv")


def extract_template_id(filename):
    """
    Extract the template ID from a filename.

    Only filenames whose stem consists entirely of digits are accepted.

    Examples:
        0.scenic   -> 0
        25.scenic  -> 25

    Non-standard names such as:
        backup_25.scenic

    return None.
    """
    stem = Path(filename).stem

    if re.fullmatch(r"\d+", stem):
        return int(stem)

    return None


def load_files(source):
    """
    Yield (relative_filename, raw_bytes_or_exception)
    for every .scenic file found in a directory or ZIP archive.
    """

    # ZIP archive
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source, "r") as archive:
            names = sorted(
                info.filename
                for info in archive.infolist()
                if info.filename.lower().endswith(".scenic")
                and not info.filename.startswith("__MACOSX")
            )

            for name in names:
                try:
                    yield name, archive.read(name)
                except Exception as exc:
                    yield name, exc

    # Directory
    elif source.is_dir():
        files = sorted(
            source.rglob("*.scenic"),
            key=lambda path: str(path.relative_to(source))
        )

        for path in files:
            relative_name = str(path.relative_to(source))

            try:
                yield relative_name, path.read_bytes()
            except OSError as exc:
                yield relative_name, exc


def decode_file(data):
    """
    Decode raw file bytes.

    UTF-8 is preferred. UTF-8 with BOM and Latin-1 are used
    as fallbacks.

    Returns:
        (decoded_text, encoding)
    """

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue

    return None, None


def build_inventory(source):
    """
    Inspect all Scenic files and return:
        rows: inventory records
        ids: mapping from template ID to filenames
    """

    rows = []
    ids = {}

    for filename, data in load_files(source):

        template_id = extract_template_id(filename)

        row = {
            "file": filename,
            "id": template_id,
            "bytes": None,
            "encoding": None,
            "lines": None,
            "code_lines": None,
            "status": "ok",
            "sha256": None,
        }

        # File could not be read
        if isinstance(data, Exception):
            row["status"] = f"unreadable: {data}"

        else:
            row["bytes"] = len(data)
            row["sha256"] = hashlib.sha256(data).hexdigest()[:16]

            # Empty file
            if len(data) == 0:
                row["encoding"] = "n/a"
                row["lines"] = 0
                row["code_lines"] = 0
                row["status"] = "empty"

            else:
                text, encoding = decode_file(data)

                row["encoding"] = encoding

                if text is None:
                    row["status"] = "unable to decode"

                else:
                    lines = text.splitlines()

                    # Count non-empty lines that are not comment-only lines
                    code_lines = [
                        line
                        for line in lines
                        if line.strip()
                        and not line.strip().startswith("#")
                    ]

                    row["lines"] = len(lines)
                    row["code_lines"] = len(code_lines)

                    if not code_lines:
                        row["status"] = "only whitespace/comments"

                    elif encoding != "utf-8":
                        row["status"] = f"ok (encoding {encoding})"

        rows.append(row)
        ids.setdefault(template_id, []).append(filename)

    return rows, ids


def write_inventory(rows, output_file):
    """
    Write the inventory records to a CSV file.
    """

    fieldnames = [
        "file",
        "id",
        "bytes",
        "encoding",
        "lines",
        "code_lines",
        "status",
        "sha256",
    ]

    # Sort numerically by template ID.
    # Files without numeric IDs are placed last.
    ordered_rows = sorted(
        rows,
        key=lambda row: (
            row["id"] is None,
            row["id"] if row["id"] is not None else float("inf"),
            row["file"],
        ),
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(ordered_rows)

    return ordered_rows


def print_summary(source, rows, ids, expected):
    """
    Print a summary of the inventory results.
    """

    found_ids = {
        template_id
        for template_id in ids
        if template_id is not None
    }

    expected_ids = set(range(expected))

    missing_ids = sorted(expected_ids - found_ids)
    unexpected_ids = sorted(found_ids - expected_ids)

    duplicate_ids = {
        template_id: filenames
        for template_id, filenames in ids.items()
        if template_id is not None and len(filenames) > 1
    }

    files_without_id = ids.get(None, [])

    problematic_files = [
        row
        for row in rows
        if row["status"] != "ok"
    ]

    code_line_counts = [
        row["code_lines"]
        for row in rows
        if row["code_lines"] is not None
        and row["code_lines"] > 0
    ]

    print(f"Source: {source}")
    print(f".scenic files found:      {len(rows)}")
    print(f"Distinct numeric IDs:     {len(found_ids)}")

    print(
        f"Missing IDs (0..{expected - 1}):  "
        f"{missing_ids or 'none'}"
    )

    print(
        f"Unexpected IDs:           "
        f"{unexpected_ids or 'none'}"
    )

    print(
        f"IDs used by >1 file:      "
        f"{duplicate_ids or 'none'}"
    )

    print(
        f"Files without a number:   "
        f"{files_without_id or 'none'}"
    )

    print(
        f"Files with issues:        "
        f"{len(problematic_files)}"
    )

    for row in problematic_files:
        print(
            f"   {row['file']}: "
            f"{row['status']}"
        )

    if code_line_counts:
        print(
            "Code lines per file:      "
            f"min {min(code_line_counts)}, "
            f"median {statistics.median(code_line_counts)}, "
            f"max {max(code_line_counts)}"
        )


def main():

    parser = argparse.ArgumentParser(
        description="Create an inventory of Scenic template files."
    )

    parser.add_argument(
        "src",
        nargs="?",
        default=str(DATA_DIR),
        help="Directory or ZIP archive containing .scenic files",
    )

    parser.add_argument(
        "--expected",
        type=int,
        default=106,
        help="Expected number of template IDs (default: 106)",
    )

    args = parser.parse_args()

    source = Path(args.src)

    # Validate input
    if not source.exists():
        sys.exit(f"Error: source not found: {source}")

    if not source.is_dir() and not (
        source.is_file()
        and source.suffix.lower() == ".zip"
    ):
        sys.exit(
            "Error: source must be either a directory "
            "or a ZIP archive."
        )

    # Build inventory
    rows, ids = build_inventory(source)

    if not rows:
        sys.exit(
            f"No .scenic files were found in: {source}"
        )

    # Write CSV and obtain numerically sorted rows
    ordered_rows = write_inventory(
        rows,
        OUTPUT_FILE
    )

    # Print summary
    print_summary(
        source,
        rows,
        ids,
        args.expected
    )

    print(
        "\nFirst 5 filenames:",
        [row["file"] for row in ordered_rows[:5]]
    )

    print(
        f"Full table written to {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()