
import hashlib
from pathlib import Path

import pymupdf


def calculate_image_hash(image_bytes):
    return hashlib.sha256(image_bytes).hexdigest()


def extract_unique_images(pdf_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(pdf_path)

    images = []
    seen_hashes = set()

    total_occurrences = 0
    duplicate_count = 0
    tiny_count = 0

    try:
        for page_number, page in enumerate(doc):

            page_images = page.get_images(full=True)

            for image_number, image_info in enumerate(page_images):

                total_occurrences += 1
                xref = image_info[0]

                image_data = doc.extract_image(xref)
                image_bytes = image_data["image"]

                width = image_data["width"]
                height = image_data["height"]

                # Ignore tiny images.
                if width < 50 or height < 50:
                    tiny_count += 1
                    continue

                image_hash = calculate_image_hash(
                    image_bytes
                )

                # Remove duplicate image content.
                if image_hash in seen_hashes:
                    duplicate_count += 1
                    continue

                seen_hashes.add(image_hash)

                extension = image_data["ext"]

                filename = (
                    f"image_{image_hash[:16]}.{extension}"
                )

                image_path = output_dir / filename

                image_path.write_bytes(image_bytes)

                images.append({
                    "image_id": image_hash,
                    "page_number": page_number,
                    "xref": xref,
                    "image_path": str(image_path),
                    "width": width,
                    "height": height,
                    "extension": extension,
                    "sha256": image_hash
                })

    finally:
        doc.close()

    print("\nIMAGE EXTRACTION SUMMARY")
    print("=" * 40)
    print("Total image occurrences:", total_occurrences)
    print("Unique images:", len(images))
    print("Duplicates removed:", duplicate_count)
    print("Tiny images skipped:", tiny_count)

    return images
