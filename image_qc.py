from __future__ import annotations

import hashlib
import json
from pathlib import Path

try:
    from PIL import Image
except ImportError as exc:
    raise RuntimeError(
        "Pillow fehlt im Controller-Venv. "
        "Installiere es mit: pip install pillow"
    ) from exc


ROOT = Path(__file__).resolve().parent

PROFILE_PATH = (
    ROOT
    / "config"
    / "qc_profiles.json"
)


def load_profiles():
    return json.loads(
        PROFILE_PATH.read_text(
            encoding="utf-8-sig"
        )
    )


def load_profile(asset_type):
    data = load_profiles()

    profiles = data.get(
        "profiles",
        {}
    )

    if asset_type not in profiles:
        raise ValueError(
            f"Kein QC-Profil f?r asset_type={asset_type!r}"
        )

    return profiles[asset_type]


def file_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def add_check(
    checks,
    *,
    check_id,
    passed,
    severity="fail",
    message,
    details=None
):
    checks.append(
        {
            "id": check_id,
            "passed": bool(passed),
            "severity": severity,
            "message": message,
            "details": details or {}
        }
    )


def technical_qc(
    image_path,
    asset_type
):
    path = Path(image_path)

    profile = load_profile(
        asset_type
    )

    checks = []

    if not path.exists():
        return {
            "version": "1.0",
            "stage": "technical_qc",
            "asset_type": asset_type,
            "path": str(path),
            "status": "FAIL",
            "checks": [
                {
                    "id": "file_exists",
                    "passed": False,
                    "severity": "fail",
                    "message": "Image file does not exist.",
                    "details": {}
                }
            ]
        }

    try:
        with Image.open(path) as image:
            image.load()

            detected_format = (
                image.format
                or path.suffix.lstrip(".")
            ).upper()

            width, height = image.size
            bands = image.getbands()

            has_alpha = (
                "A" in bands
            )

            add_check(
                checks,
                check_id="file_readable",
                passed=True,
                message="Image opened successfully."
            )

            allowed_formats = {
                value.upper()
                for value in profile.get(
                    "allowed_formats",
                    []
                )
            }

            add_check(
                checks,
                check_id="format",
                passed=(
                    not allowed_formats
                    or detected_format
                    in allowed_formats
                ),
                message=(
                    f"Detected format: "
                    f"{detected_format}"
                ),
                details={
                    "detected":
                        detected_format,

                    "allowed":
                        sorted(
                            allowed_formats
                        )
                }
            )

            min_width = profile.get(
                "min_width"
            )

            min_height = profile.get(
                "min_height"
            )

            resolution_ok = (
                (
                    min_width is None
                    or width >= min_width
                )
                and
                (
                    min_height is None
                    or height >= min_height
                )
            )

            add_check(
                checks,
                check_id="resolution",
                passed=resolution_ok,
                message=(
                    f"Resolution: "
                    f"{width}x{height}"
                ),
                details={
                    "width": width,
                    "height": height,
                    "min_width": min_width,
                    "min_height": min_height
                }
            )

            required_ratio = profile.get(
                "required_aspect_ratio"
            )

            tolerance = profile.get(
                "aspect_ratio_tolerance"
            )

            if required_ratio is not None:

                actual_ratio = (
                    width / height
                    if height
                    else 0
                )

                ratio_ok = (
                    abs(
                        actual_ratio
                        - required_ratio
                    )
                    <= tolerance
                )

                add_check(
                    checks,
                    check_id="aspect_ratio",
                    passed=ratio_ok,
                    message=(
                        f"Aspect ratio: "
                        f"{actual_ratio:.4f}"
                    ),
                    details={
                        "actual":
                            actual_ratio,

                        "required":
                            required_ratio,

                        "tolerance":
                            tolerance
                    }
                )

            require_alpha = profile.get(
                "require_alpha",
                False
            )

            if require_alpha:
                add_check(
                    checks,
                    check_id="alpha_channel",
                    passed=has_alpha,
                    message=(
                        "Alpha channel present."
                        if has_alpha
                        else
                        "Required alpha channel missing."
                    )
                )

            min_margin_ratio = (
                profile.get(
                    "min_margin_ratio"
                )
            )

            if (
                min_margin_ratio is not None
                and has_alpha
            ):
                alpha = image.getchannel(
                    "A"
                )

                # Ignore near-transparent antialiasing noise.
                alpha_mask = alpha.point(
                    lambda value:
                        255
                        if value > 8
                        else 0
                )

                bbox = alpha_mask.getbbox()

                if bbox is None:
                    add_check(
                        checks,
                        check_id="visible_content",
                        passed=False,
                        message=(
                            "Image is fully transparent."
                        )
                    )

                else:
                    left, top, right, bottom = (
                        bbox
                    )

                    margins = {
                        "left":
                            left / width,

                        "top":
                            top / height,

                        "right":
                            (
                                width - right
                            ) / width,

                        "bottom":
                            (
                                height - bottom
                            ) / height
                    }

                    smallest_margin = min(
                        margins.values()
                    )

                    margin_ok = (
                        smallest_margin
                        >= min_margin_ratio
                    )

                    add_check(
                        checks,
                        check_id="content_margins",
                        passed=margin_ok,
                        message=(
                            "Content has sufficient "
                            "transparent outer margins."
                            if margin_ok
                            else
                            "Visible content is too close "
                            "to one or more image edges."
                        ),
                        details={
                            "margins":
                                margins,

                            "required_minimum":
                                min_margin_ratio,

                            "bbox_pixels":
                                [
                                    left,
                                    top,
                                    right,
                                    bottom
                                ]
                        }
                    )

            alpha_stats = None

            if has_alpha:
                alpha = image.getchannel(
                    "A"
                )

                histogram = alpha.histogram()
                total = width * height

                transparent_pixels = sum(
                    histogram[:9]
                )

                opaque_pixels = sum(
                    histogram[247:]
                )

                alpha_stats = {
                    "transparent_fraction":
                        (
                            transparent_pixels
                            / total
                        ),

                    "opaque_fraction":
                        (
                            opaque_pixels
                            / total
                        )
                }

    except Exception as exc:

        add_check(
            checks,
            check_id="file_readable",
            passed=False,
            message=(
                f"Image could not be read: {exc}"
            )
        )

        width = None
        height = None
        detected_format = None
        has_alpha = None
        alpha_stats = None

    failures = [
        check
        for check in checks
        if (
            not check["passed"]
            and check["severity"]
            == "fail"
        )
    ]

    warnings = [
        check
        for check in checks
        if (
            not check["passed"]
            and check["severity"]
            == "warn"
        )
    ]

    status = (
        "FAIL"
        if failures
        else (
            "WARN"
            if warnings
            else "PASS"
        )
    )

    return {
        "version": "1.0",
        "stage": "technical_qc",
        "asset_type": asset_type,
        "path": str(path),
        "status": status,

        "metadata": {
            "format":
                detected_format,

            "width":
                width,

            "height":
                height,

            "has_alpha":
                has_alpha,

            "sha256":
                file_sha256(path),

            "alpha":
                alpha_stats
        },

        "checks": checks,

        "summary": {
            "passed":
                sum(
                    1
                    for check in checks
                    if check["passed"]
                ),

            "failed":
                len(failures),

            "warnings":
                len(warnings)
        }
    }


if __name__ == "__main__":
    import tempfile

    from PIL import Image, ImageDraw

    tests = []

    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)

        # ----------------------------------------------------
        # GOOD INVENTORY ICON
        # ----------------------------------------------------

        good = temp / "good.png"

        image = Image.new(
            "RGBA",
            (512, 512),
            (0, 0, 0, 0)
        )

        draw = ImageDraw.Draw(
            image
        )

        draw.rectangle(
            (96, 96, 416, 416),
            fill=(255, 255, 255, 255)
        )

        image.save(good)

        tests.append(
            (
                "Good Inventory Icon",
                good,
                "PASS"
            )
        )

        # ----------------------------------------------------
        # CROPPED / EDGE TOUCHING
        # ----------------------------------------------------

        cropped = temp / "cropped.png"

        image = Image.new(
            "RGBA",
            (512, 512),
            (0, 0, 0, 0)
        )

        draw = ImageDraw.Draw(
            image
        )

        draw.rectangle(
            (0, 80, 400, 430),
            fill=(255, 255, 255, 255)
        )

        image.save(cropped)

        tests.append(
            (
                "Cropped Inventory Icon",
                cropped,
                "FAIL"
            )
        )

        # ----------------------------------------------------
        # NO ALPHA
        # ----------------------------------------------------

        no_alpha = temp / "no_alpha.png"

        image = Image.new(
            "RGB",
            (512, 512),
            (255, 255, 255)
        )

        image.save(no_alpha)

        tests.append(
            (
                "Missing Alpha",
                no_alpha,
                "FAIL"
            )
        )

        # ----------------------------------------------------
        # TOO SMALL
        # ----------------------------------------------------

        small = temp / "small.png"

        image = Image.new(
            "RGBA",
            (256, 256),
            (0, 0, 0, 0)
        )

        draw = ImageDraw.Draw(
            image
        )

        draw.rectangle(
            (48, 48, 208, 208),
            fill=(255, 255, 255, 255)
        )

        image.save(small)

        tests.append(
            (
                "Too Small",
                small,
                "FAIL"
            )
        )

        passed = 0

        for (
            name,
            path,
            expected
        ) in tests:

            result = technical_qc(
                path,
                "inventory_icon"
            )

            ok = (
                result["status"]
                == expected
            )

            if ok:
                passed += 1

            print("=" * 70)
            print(name)
            print(
                "PASS"
                if ok
                else "FAIL"
            )
            print(
                "Expected:",
                expected
            )
            print(
                "Actual  :",
                result["status"]
            )

            for check in result[
                "checks"
            ]:
                symbol = (
                    "?"
                    if check["passed"]
                    else "?"
                )

                print(
                    f"  {symbol} "
                    f"{check['id']}: "
                    f"{check['message']}"
                )

        print()
        print("=" * 70)
        print(
            f"ERGEBNIS: "
            f"{passed}/{len(tests)} "
            "Technical-QC-Tests bestanden"
        )
