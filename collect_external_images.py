from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent
API_ROOT = "https://api.inaturalist.org/v1"
OUTPUT_DIR = ROOT / "results" / "inaturalist_external"
METADATA_PATH = OUTPUT_DIR / "metadata.csv"
SUMMARY_PATH = OUTPUT_DIR / "availability_summary.json"
LABELS_PATH = ROOT / "dataset" / "archive (1)" / "labels" / "labels.csv"
DEFAULT_FINETUNE_DIR = ROOT / "external_finetune_images"
DEFAULT_TEST_DIR = ROOT / "external_test_images"
PER_PAGE = 200
DEFAULT_METADATA_LIMIT = 100
REQUEST_DELAY_SECONDS = 0.5
DOWNLOAD_DELAY_SECONDS = 0.75
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MIN_IMAGE_DIMENSION = 224
MAX_PER_OBSERVER = 2
MAX_PER_OBSERVED_YEAR = 10
USER_AGENT = "FieldLensExternalImageResearch/1.1 (metadata and licensed images)"
SUITABLE_LICENSES = ("cc0", "cc-by", "cc-by-sa")
EXPECTED_CLASS_NAMES = {
    0: "Chinee apple",
    1: "Lantana",
    2: "Parkinsonia",
    3: "Parthenium",
    4: "Prickly acacia",
    5: "Rubber vine",
    6: "Siam weed",
    7: "Snake weed",
    8: "Negative",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
KNOWN_IMAGE_RANKS = {"species", "subspecies", "variety", "form"}

# Names follow the DeepWeeds class labels. Prickly acacia is Vachellia nilotica,
# also historically named Acacia nilotica. Snake weed is explicitly genus-level.
TARGET_TAXA = (
    {
        "class_name": "Chinee apple",
        "deepweeds_scientific_name": "Ziziphus mauritiana",
        "scientific_name": "Ziziphus mauritiana",
        "taxon_id": 123697,
        "rank": "species",
    },
    {
        "class_name": "Lantana",
        "deepweeds_scientific_name": "Lantana camara",
        "scientific_name": "Lantana camara",
        "taxon_id": 50333,
        "rank": "species",
    },
    {
        "class_name": "Parkinsonia",
        "deepweeds_scientific_name": "Parkinsonia aculeata",
        "scientific_name": "Parkinsonia aculeata",
        "taxon_id": 62829,
        "rank": "species",
    },
    {
        "class_name": "Parthenium",
        "deepweeds_scientific_name": "Parthenium hysterophorus",
        "scientific_name": "Parthenium hysterophorus",
        "taxon_id": 126424,
        "rank": "species",
    },
    {
        "class_name": "Prickly acacia",
        "deepweeds_scientific_name": "Vachellia nilotica (Acacia nilotica)",
        "scientific_name": "Vachellia nilotica",
        "taxon_id": 557826,
        "rank": "species",
    },
    {
        "class_name": "Rubber vine",
        "deepweeds_scientific_name": "Cryptostegia grandiflora",
        "scientific_name": "Cryptostegia grandiflora",
        "taxon_id": 84815,
        "rank": "species",
    },
    {
        "class_name": "Siam weed",
        "deepweeds_scientific_name": "Chromolaena odorata",
        "scientific_name": "Chromolaena odorata",
        "taxon_id": 199400,
        "rank": "species",
    },
    {
        "class_name": "Snake weed",
        "deepweeds_scientific_name": "Stachytarpheta spp.",
        "scientific_name": "Stachytarpheta",
        "taxon_id": 83139,
        "rank": "genus",
    },
)


def api_get(endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
    url = f"{API_ROOT}/{endpoint}?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)
            time.sleep(REQUEST_DELAY_SECONDS)
            return payload
        except HTTPError as error:
            if error.code == 429 or 500 <= error.code < 600:
                retry_after = error.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"iNaturalist API request failed for {url}: HTTP {error.code}"
            ) from error
        except (URLError, TimeoutError) as error:
            if attempt < 2:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"iNaturalist API request failed for {url}: {error}") from error
    raise RuntimeError(f"iNaturalist API request failed after retries: {url}")


def validate_deepweeds_labels() -> None:
    if not LABELS_PATH.is_file():
        raise FileNotFoundError(f"DeepWeeds labels file not found: {LABELS_PATH}")

    observed_classes: dict[int, str] = {}
    with LABELS_PATH.open("r", newline="", encoding="utf-8") as labels_file:
        for row in csv.DictReader(labels_file):
            class_id = int(row["Label"])
            class_name = row["Species"].strip()
            previous_name = observed_classes.setdefault(class_id, class_name)
            if previous_name != class_name:
                raise ValueError(
                    f"DeepWeeds class {class_id} has conflicting labels: "
                    f"{previous_name!r} and {class_name!r}"
                )

    if observed_classes != EXPECTED_CLASS_NAMES:
        raise ValueError(
            "DeepWeeds class IDs or labels differ from the expected mapping. "
            f"Found: {observed_classes}"
        )


def validate_observation_taxon(
    observation: dict[str, Any], target: dict[str, Any]
) -> tuple[bool, str]:
    taxon = observation.get("taxon") or {}
    observed_id = taxon.get("id")
    observed_name = taxon.get("name")
    observed_rank = taxon.get("rank")
    ancestor_ids = taxon.get("ancestor_ids")

    if not isinstance(ancestor_ids, list):
        return False, "taxon ancestry missing"
    if target["taxon_id"] not in ancestor_ids:
        return False, "observation taxon is not a descendant of the verified target"
    if observed_rank not in KNOWN_IMAGE_RANKS:
        return False, f"taxon rank is too broad or unsupported: {observed_rank}"
    if target["rank"] == "genus":
        if observed_id == target["taxon_id"]:
            return False, "genus-only observation is taxonomically uncertain"
        if not isinstance(observed_name, str) or not observed_name.startswith(
            target["scientific_name"] + " "
        ):
            return False, "observed scientific name does not match the target genus"
    return True, ""


def verify_taxa() -> list[dict[str, Any]]:
    validate_deepweeds_labels()
    verified = []
    for target in TARGET_TAXA:
        response = api_get(
            "taxa/autocomplete",
            {"q": target["scientific_name"], "per_page": 30},
        )
        matches = [
            taxon
            for taxon in response.get("results", [])
            if taxon.get("id") == target["taxon_id"]
            and taxon.get("name") == target["scientific_name"]
            and taxon.get("rank") == target["rank"]
        ]
        if not matches:
            raise RuntimeError(
                "Taxon verification failed for "
                f"{target['class_name']}: expected "
                f"{target['scientific_name']} (taxon {target['taxon_id']}, "
                f"rank {target['rank']}). Check the current iNaturalist taxonomy."
            )
        verified.append(
            {
                **target,
                "verified_taxon_name": matches[0]["name"],
                "verified_rank": matches[0]["rank"],
            }
        )
    return verified


def observation_params(taxon_id: int, per_page: int, page: int) -> dict[str, Any]:
    return {
        "taxon_id": taxon_id,
        "quality_grade": "research",
        "photos": "true",
        "photo_license": ",".join(SUITABLE_LICENSES),
        "order_by": "created_at",
        "order": "desc",
        "per_page": per_page,
        "page": page,
    }


def fetch_licensed_observations(
    target: dict[str, Any],
    metadata_limit: int,
) -> tuple[int, list[dict[str, Any]], int, list[dict[str, Any]]]:
    count_response = api_get(
        "observations",
        observation_params(target["taxon_id"], per_page=1, page=1),
    )
    available_observations = int(count_response.get("total_results", 0))
    limit = available_observations
    if metadata_limit > 0:
        limit = min(limit, metadata_limit)

    observation_rows: list[dict[str, Any]] = []
    uncertain_rows: list[dict[str, Any]] = []
    listed_observations = 0
    page = 1
    while listed_observations < limit:
        page_size = min(PER_PAGE, limit - listed_observations)
        response = api_get(
            "observations",
            observation_params(target["taxon_id"], page_size, page),
        )
        observations = response.get("results", [])
        if not observations:
            break

        for observation in observations:
            observation_taxon = observation.get("taxon") or {}
            observation_id = observation.get("id")
            observation_url = observation.get("uri") or (
                f"https://www.inaturalist.org/observations/{observation_id}"
            )
            taxon_is_valid, reason = validate_observation_taxon(observation, target)
            if not taxon_is_valid:
                uncertain_rows.append(
                    {
                        "class_name": target["class_name"],
                        "observation_id": observation_id,
                        "observation_url": observation_url,
                        "observation_taxon_id": observation_taxon.get("id"),
                        "observation_taxon_name": observation_taxon.get("name"),
                        "observation_taxon_rank": observation_taxon.get("rank"),
                        "reason_skipped": reason,
                    }
                )
                listed_observations += 1
                continue
            for photo in observation.get("photos", []):
                license_code = photo.get("license_code")
                if license_code not in SUITABLE_LICENSES:
                    continue
                observation_rows.append(
                    {
                        "class_name": target["class_name"],
                        "deepweeds_scientific_name": target[
                            "deepweeds_scientific_name"
                        ],
                        "target_scientific_name": target["scientific_name"],
                        "target_taxon_id": target["taxon_id"],
                        "observation_id": observation_id,
                        "observation_url": observation_url,
                        "observation_taxon_id": observation_taxon.get("id"),
                        "observation_taxon_name": observation_taxon.get("name"),
                        "observation_taxon_rank": observation_taxon.get("rank"),
                        "photo_id": photo.get("id"),
                        "photo_url": photo.get("url"),
                        "license_code": license_code,
                        "attribution": photo.get("attribution"),
                    }
                )
            listed_observations += 1

        page += 1

    return available_observations, observation_rows, listed_observations, uncertain_rows


def write_reports(
    target_results: list[dict[str, Any]],
    metadata_rows: list[dict[str, Any]],
    uncertain_rows: list[dict[str, Any]],
    output_dir: Path,
    metadata_limit: int,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.csv"
    fieldnames = [
        "class_name",
        "deepweeds_scientific_name",
        "target_scientific_name",
        "target_taxon_id",
        "observation_id",
        "observation_url",
        "observation_taxon_id",
        "observation_taxon_name",
        "observation_taxon_rank",
        "photo_id",
        "photo_url",
        "license_code",
        "attribution",
    ]
    with metadata_path.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)

    uncertain_path = output_dir / "uncertain_taxa.csv"
    uncertain_fields = [
        "class_name",
        "observation_id",
        "observation_url",
        "observation_taxon_id",
        "observation_taxon_name",
        "observation_taxon_rank",
        "reason_skipped",
    ]
    with uncertain_path.open("w", newline="", encoding="utf-8") as uncertain_file:
        writer = csv.DictWriter(uncertain_file, fieldnames=uncertain_fields)
        writer.writeheader()
        writer.writerows(uncertain_rows)

    summary_path = output_dir / "availability_summary.json"
    summary = {
        "api": "https://api.inaturalist.org/v1",
        "quality_grade": "research",
        "photo_license_filter": list(SUITABLE_LICENSES),
        "metadata_limit_per_class": metadata_limit or "all available",
        "image_downloaded": False,
        "classes": target_results,
        "metadata_csv": str(metadata_path),
        "uncertain_taxa_csv": str(uncertain_path),
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    return metadata_path, summary_path, uncertain_path


def image_digest(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    difference_hash = 0
    for row in range(8):
        for column in range(8):
            difference_hash = (difference_hash << 1) | int(
                pixels[row * 9 + column] > pixels[row * 9 + column + 1]
            )
    return difference_hash


def read_valid_image(path: Path) -> tuple[str, int, int] | None:
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            image.load()
            digest = image_digest(image)
            return hashlib.sha256(path.read_bytes()).hexdigest(), digest, image.width * image.height
    except (OSError, UnidentifiedImageError, ValueError):
        return None


def load_existing_images(
    finetune_dir: Path,
    test_dir: Path,
) -> tuple[dict[str, int], set[str], list[int]]:
    class_counts = {target["class_name"]: 0 for target in TARGET_TAXA}
    exact_hashes: set[str] = set()
    difference_hashes: list[int] = []
    checked: set[Path] = set()

    for base in (finetune_dir, test_dir):
        if not base.is_dir():
            continue
        for image_path in base.rglob("*"):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            resolved_path = image_path.resolve()
            if resolved_path in checked:
                continue
            checked.add(resolved_path)
            digest = read_valid_image(image_path)
            if digest is None:
                continue
            exact_hash, difference_hash, _ = digest
            exact_hashes.add(exact_hash)
            difference_hashes.append(difference_hash)
            try:
                relative_parts = image_path.relative_to(finetune_dir).parts
            except ValueError:
                continue
            if (
                len(relative_parts) == 2
                and relative_parts[0] in class_counts
                and image_path.parent == finetune_dir / relative_parts[0]
            ):
                class_counts[relative_parts[0]] += 1
    return class_counts, exact_hashes, difference_hashes


def urls_for_photo(photo_url: str) -> list[str]:
    parsed = urlparse(photo_url)
    allowed_hosts = {"inaturalist-open-data.s3.amazonaws.com", "static.inaturalist.org"}
    if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
        raise ValueError(f"Untrusted iNaturalist photo URL: {photo_url}")
    urls = []
    for size in ("original", "large"):
        candidate_path = re.sub(r"/(?:square|small|medium|large|original)(?=\.)", f"/{size}", parsed.path)
        candidate = parsed._replace(path=candidate_path).geturl()
        if candidate not in urls:
            urls.append(candidate)
    return urls


def download_bytes(url: str) -> bytes:
    parsed = urlparse(url)
    allowed_hosts = {"inaturalist-open-data.s3.amazonaws.com", "static.inaturalist.org"}
    if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
        raise ValueError(f"Untrusted iNaturalist photo URL: {url}")
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        time.sleep(DOWNLOAD_DELAY_SECONDS)
        try:
            with urlopen(request, timeout=45) as response:
                payload = response.read(MAX_IMAGE_BYTES + 1)
            if len(payload) > MAX_IMAGE_BYTES:
                raise ValueError("image exceeds 25 MB download limit")
            return payload
        except HTTPError as error:
            if error.code == 429 or 500 <= error.code < 600:
                retry_after = error.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
                time.sleep(delay)
                continue
            raise RuntimeError(f"HTTP {error.code} while downloading image") from error
        except (URLError, TimeoutError) as error:
            if attempt < 2:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"network error while downloading image: {error}") from error
    raise RuntimeError("image download failed after retries")


def decode_downloaded_image(image_bytes: bytes) -> tuple[Image.Image, str, int, str]:
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            image_format = source.format or "JPEG"
            image = ImageOps.exif_transpose(source)
            image.load()
        image = image.copy()
    except (OSError, UnidentifiedImageError, ValueError) as error:
        raise ValueError(f"download is not a readable image: {error}") from error
    if image.width < MIN_IMAGE_DIMENSION or image.height < MIN_IMAGE_DIMENSION:
        raise ValueError(
            f"image is too small ({image.width}x{image.height}); "
            f"minimum is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}"
        )
    file_hash = hashlib.sha256(image_bytes).hexdigest()
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    difference_hash = 0
    for row in range(8):
        for column in range(8):
            difference_hash = (difference_hash << 1) | int(
                pixels[row * 9 + column] > pixels[row * 9 + column + 1]
            )
    return image, file_hash, difference_hash, image_format


def duplicate_reason(
    file_hash: str,
    difference_hash: int,
    exact_hashes: set[str],
    difference_hashes: list[int],
) -> str | None:
    if file_hash in exact_hashes:
        return "duplicate file content"
    if any((difference_hash ^ known).bit_count() <= 2 for known in difference_hashes):
        return "near-duplicate image content"
    return None


def best_photo_for_observation(observation: dict[str, Any]) -> list[dict[str, Any]]:
    photos = [
        photo
        for photo in observation.get("photos", [])
        if photo.get("license_code") in SUITABLE_LICENSES and photo.get("url")
    ]
    return sorted(
        photos,
        key=lambda photo: (
            (photo.get("original_dimensions") or {}).get("width", 0)
            * (photo.get("original_dimensions") or {}).get("height", 0)
        ),
        reverse=True,
    )


def iter_licensed_observations(target: dict[str, Any]):
    page = 1
    while True:
        response = api_get(
            "observations",
            observation_params(target["taxon_id"], PER_PAGE, page),
        )
        observations = response.get("results", [])
        if not observations:
            return
        yield from observations
        if len(observations) < PER_PAGE:
            return
        page += 1


def append_unique_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
    unique_fields: tuple[str, ...],
) -> None:
    existing_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    if path.is_file():
        with path.open("r", newline="", encoding="utf-8") as existing_file:
            for row in csv.DictReader(existing_file):
                existing_rows.append(row)
                seen.add(tuple(row.get(field, "") for field in unique_fields))
    for row in rows:
        key = tuple(str(row.get(field, "")) for field in unique_fields)
        if key not in seen:
            existing_rows.append(row)
            seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)


def download_class_images(
    target: dict[str, Any],
    max_images: int,
    finetune_dir: Path,
    exact_hashes: set[str],
    difference_hashes: list[int],
    current_count: int,
) -> dict[str, Any]:
    class_dir = finetune_dir / target["class_name"]
    class_dir.mkdir(parents=True, exist_ok=True)
    remaining = max(0, max_images - current_count)
    count_response = api_get(
        "observations",
        observation_params(target["taxon_id"], per_page=1, page=1),
    )
    available = int(count_response.get("total_results", 0))
    metadata_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    uncertain_rows: list[dict[str, Any]] = []
    downloaded = 0
    skipped_duplicates = 0
    skipped_diversity = 0
    observer_counts: dict[str, int] = {}
    year_counts: dict[str, int] = {}
    seen_observations: set[int] = set()

    if remaining:
        for observation in iter_licensed_observations(target):
            observation_id = observation.get("id")
            if observation_id in seen_observations:
                continue
            seen_observations.add(observation_id)
            is_valid_taxon, reason = validate_observation_taxon(observation, target)
            if not is_valid_taxon:
                uncertain_rows.append(
                    {
                        "class_name": target["class_name"],
                        "observation_id": observation_id,
                        "observation_url": observation.get("uri"),
                        "observation_taxon_id": (observation.get("taxon") or {}).get("id"),
                        "observation_taxon_name": (observation.get("taxon") or {}).get("name"),
                        "observation_taxon_rank": (observation.get("taxon") or {}).get("rank"),
                        "reason_skipped": reason,
                    }
                )
                continue

            user_login = (observation.get("user") or {}).get("login")
            observed_year = str(observation.get("observed_on") or "")[:4]
            if user_login and observer_counts.get(user_login, 0) >= MAX_PER_OBSERVER:
                skipped_diversity += 1
                continue
            if observed_year.isdigit() and year_counts.get(observed_year, 0) >= MAX_PER_OBSERVED_YEAR:
                skipped_diversity += 1
                continue

            photos = best_photo_for_observation(observation)
            if not photos:
                failure_rows.append(
                    {
                        "class_name": target["class_name"],
                        "observation_id": observation_id,
                        "observation_url": observation.get("uri"),
                        "photo_id": "",
                        "photo_url": "",
                        "license_code": "",
                        "attribution": "",
                        "failure_reason": "no photo with an allowed license",
                    }
                )
                continue

            for photo in photos:
                photo_id = photo.get("id")
                photo_url = photo["url"]
                license_code = photo.get("license_code")
                dimensions = photo.get("original_dimensions") or {}
                if dimensions and (
                    dimensions.get("width", 0) < MIN_IMAGE_DIMENSION
                    or dimensions.get("height", 0) < MIN_IMAGE_DIMENSION
                ):
                    failure_rows.append(
                        {
                            "class_name": target["class_name"],
                            "observation_id": observation_id,
                            "observation_url": observation.get("uri"),
                            "photo_id": photo_id,
                            "photo_url": photo_url,
                            "license_code": license_code,
                            "attribution": photo.get("attribution"),
                            "failure_reason": (
                                f"source dimensions below {MIN_IMAGE_DIMENSION}x"
                                f"{MIN_IMAGE_DIMENSION}"
                            ),
                        }
                    )
                    continue
                try:
                    image_urls = urls_for_photo(photo_url)
                    last_error: str | None = None
                    for image_url in image_urls:
                        try:
                            image_bytes = download_bytes(image_url)
                            image, file_hash, difference_hash, image_format = (
                                decode_downloaded_image(image_bytes)
                            )
                            break
                        except (RuntimeError, ValueError) as error:
                            last_error = str(error)
                    else:
                        raise RuntimeError(last_error or "all image resolutions failed")
                except (RuntimeError, ValueError) as error:
                    failure_rows.append(
                        {
                            "class_name": target["class_name"],
                            "observation_id": observation_id,
                            "observation_url": observation.get("uri"),
                            "photo_id": photo_id,
                            "photo_url": photo_url,
                            "license_code": license_code,
                            "attribution": photo.get("attribution"),
                            "failure_reason": str(error),
                        }
                    )
                    continue

                duplicate = duplicate_reason(
                    file_hash, difference_hash, exact_hashes, difference_hashes
                )
                if duplicate:
                    skipped_duplicates += 1
                    continue

                extension = {
                    "jpeg": ".jpg",
                    "jpg": ".jpg",
                    "png": ".png",
                    "webp": ".webp",
                    "bmp": ".bmp",
                    "tiff": ".tif",
                    "tif": ".tif",
                }.get(image_format.lower(), ".jpg")
                destination = class_dir / f"inat_{observation_id}_{photo_id}{extension}"
                try:
                    with destination.open("xb") as image_file:
                        image_file.write(image_bytes)
                except FileExistsError:
                    skipped_duplicates += 1
                    continue

                taxon = observation.get("taxon") or {}
                metadata_rows.append(
                    {
                        "class_name": target["class_name"],
                        "deepweeds_scientific_name": target["deepweeds_scientific_name"],
                        "target_scientific_name": target["scientific_name"],
                        "target_taxon_id": target["taxon_id"],
                        "observation_id": observation_id,
                        "observation_url": observation.get("uri"),
                        "observation_taxon_id": taxon.get("id"),
                        "observation_taxon_name": taxon.get("name"),
                        "observation_taxon_rank": taxon.get("rank"),
                        "photo_id": photo_id,
                        "photo_url": photo_url,
                        "download_url": image_url,
                        "download_path": str(destination),
                        "width": image.width,
                        "height": image.height,
                        "license_code": license_code,
                        "attribution": photo.get("attribution"),
                        "observer": user_login or "",
                        "observed_on": observation.get("observed_on") or "",
                    }
                )
                exact_hashes.add(file_hash)
                difference_hashes.append(difference_hash)
                downloaded += 1
                if user_login:
                    observer_counts[user_login] = observer_counts.get(user_login, 0) + 1
                if observed_year.isdigit():
                    year_counts[observed_year] = year_counts.get(observed_year, 0) + 1
                break

            if downloaded >= remaining:
                break

    return {
        "class_name": target["class_name"],
        "scientific_name": target["scientific_name"],
        "taxon_id": target["taxon_id"],
        "eligible_observations": available,
        "existing_valid_images": current_count,
        "new_downloads": downloaded,
        "total_valid_images": current_count + downloaded,
        "download_failures": len(failure_rows),
        "skipped_uncertain_taxa": len(uncertain_rows),
        "skipped_duplicates": skipped_duplicates,
        "skipped_for_diversity": skipped_diversity,
        "metadata_rows": metadata_rows,
        "failure_rows": failure_rows,
        "uncertain_rows": uncertain_rows,
    }


def run_download_mode(
    targets: list[dict[str, Any]],
    max_images: int,
    finetune_dir: Path,
    test_dir: Path,
    output_dir: Path,
) -> None:
    if max_images < 1:
        raise ValueError("--max-images-per-class must be at least 1")
    class_counts, exact_hashes, difference_hashes = load_existing_images(
        finetune_dir, test_dir
    )
    results = []
    all_metadata: list[dict[str, Any]] = []
    all_failures: list[dict[str, Any]] = []
    all_uncertain: list[dict[str, Any]] = []
    for target in targets:
        result = download_class_images(
            target,
            max_images,
            finetune_dir,
            exact_hashes,
            difference_hashes,
            class_counts[target["class_name"]],
        )
        all_metadata.extend(result.pop("metadata_rows"))
        all_failures.extend(result.pop("failure_rows"))
        all_uncertain.extend(result.pop("uncertain_rows"))
        results.append(result)
        print(
            f"{target['class_name']}: {result['new_downloads']} downloaded; "
            f"{result['download_failures']} failures; "
            f"{result['skipped_uncertain_taxa']} uncertain taxa skipped; "
            f"{result['skipped_duplicates']} duplicates skipped."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    download_fields = [
        "class_name",
        "deepweeds_scientific_name",
        "target_scientific_name",
        "target_taxon_id",
        "observation_id",
        "observation_url",
        "observation_taxon_id",
        "observation_taxon_name",
        "observation_taxon_rank",
        "photo_id",
        "photo_url",
        "download_url",
        "download_path",
        "width",
        "height",
        "license_code",
        "attribution",
        "observer",
        "observed_on",
    ]
    append_unique_csv(
        output_dir / "download_metadata.csv",
        download_fields,
        all_metadata,
        ("class_name", "photo_id"),
    )
    failure_fields = [
        "class_name",
        "observation_id",
        "observation_url",
        "photo_id",
        "photo_url",
        "license_code",
        "attribution",
        "failure_reason",
    ]
    append_unique_csv(
        output_dir / "download_failures.csv",
        failure_fields,
        all_failures,
        ("class_name", "observation_id", "photo_id", "failure_reason"),
    )
    uncertain_fields = [
        "class_name",
        "observation_id",
        "observation_url",
        "observation_taxon_id",
        "observation_taxon_name",
        "observation_taxon_rank",
        "reason_skipped",
    ]
    append_unique_csv(
        output_dir / "download_uncertain_taxa.csv",
        uncertain_fields,
        all_uncertain,
        ("class_name", "observation_id", "reason_skipped"),
    )
    summary_path = output_dir / "download_summary.json"
    summary = {
        "api": API_ROOT,
        "quality_grade": "research",
        "photo_license_filter": list(SUITABLE_LICENSES),
        "max_images_per_class": max_images,
        "negative_images_collected": False,
        "test_images_modified": False,
        "classes": results,
        "download_metadata_csv": str(output_dir / "download_metadata.csv"),
        "download_failures_csv": str(output_dir / "download_failures.csv"),
        "uncertain_taxa_csv": str(output_dir / "download_uncertain_taxa.csv"),
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    print(f"Download summary: {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Collect research-grade iNaturalist observation and licensed photo "
            "metadata. Image download is optional."
        )
    )
    parser.add_argument(
        "--download-images",
        action="store_true",
        help=(
            "Download licensed images into the corresponding "
            "external_finetune_images class folders."
        ),
    )
    parser.add_argument(
        "--max-images-per-class",
        type=int,
        default=50,
        help="Maximum valid fine-tuning images to keep per weed class (default: 50).",
    )
    parser.add_argument(
        "--metadata-limit-per-class",
        type=int,
        default=DEFAULT_METADATA_LIMIT,
        help=(
            "Maximum observations to list per class; use 0 to list all available. "
            "Availability counts always include all matching observations."
        ),
    )
    parser.add_argument(
        "--finetune-dir",
        type=Path,
        default=DEFAULT_FINETUNE_DIR,
        help="Destination class folders for optional downloads.",
    )
    parser.add_argument(
        "--test-images-dir",
        type=Path,
        default=DEFAULT_TEST_DIR,
        help="Existing test-image directory used for duplicate checks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for the metadata CSV and availability summary.",
    )
    args = parser.parse_args()
    if args.metadata_limit_per_class < 0:
        parser.error("--metadata-limit-per-class must be zero or a positive integer.")
    if args.max_images_per_class < 1:
        parser.error("--max-images-per-class must be at least 1.")

    targets = verify_taxa()
    output_dir = args.output_dir.resolve()
    if args.download_images:
        run_download_mode(
            targets,
            args.max_images_per_class,
            args.finetune_dir.resolve(),
            args.test_images_dir.resolve(),
            output_dir,
        )
        return

    results: list[dict[str, Any]] = []
    all_metadata_rows: list[dict[str, Any]] = []
    all_uncertain_rows: list[dict[str, Any]] = []
    for target in targets:
        available, rows, listed, uncertain = fetch_licensed_observations(
            target, args.metadata_limit_per_class
        )
        results.append(
            {
                "class_name": target["class_name"],
                "deepweeds_scientific_name": target[
                    "deepweeds_scientific_name"
                ],
                "scientific_name": target["scientific_name"],
                "taxon_id": target["taxon_id"],
                "rank": target["rank"],
                "research_grade_observations_with_licensed_photos": available,
                "observations_listed_in_metadata": listed,
                "licensed_photo_records_listed": len(rows),
                "uncertain_taxa_skipped": len(uncertain),
            }
        )
        all_metadata_rows.extend(rows)
        all_uncertain_rows.extend(uncertain)
        print(
            f"{target['class_name']} ({target['scientific_name']}, "
            f"taxon {target['taxon_id']}): {available} eligible observations; "
            f"{listed} checked, {len(rows)} licensed photo records; "
            f"{len(uncertain)} uncertain taxa skipped."
        )

    metadata_path, summary_path, uncertain_path = write_reports(
        results,
        all_metadata_rows,
        all_uncertain_rows,
        output_dir,
        args.metadata_limit_per_class,
    )
    print("Images downloaded: 0")
    print(f"Metadata CSV: {metadata_path}")
    print(f"Availability summary: {summary_path}")
    print(f"Uncertain taxa report: {uncertain_path}")


if __name__ == "__main__":
    main()
