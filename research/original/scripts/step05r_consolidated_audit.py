
# ============================================================
# CAUSALMARK-NET
# STEP 05: CONSOLIDATED ALIGNMENT AND LEAKAGE AUDIT
# ============================================================

import os
import cv2
import json
import time
import hashlib
import sqlite3
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from tqdm.auto import tqdm

ROOT = Path(r"E:\CausalMark_Net")
SPLITS = ROOT / "splits"
REPORTS = ROOT / "reports"
META = ROOT / "metadata"

OUTPUT = REPORTS / "step05_consolidated_audit_report.json"

DB = META / "step05_integrity_audit.sqlite"

FINAL_PAIRS = SPLITS / "step05_verified_ffpp_pairs.csv"
FINAL_EXTERNAL = SPLITS / "step05_external_evaluation_candidates.csv"
EXCLUSIONS = SPLITS / "step05_excluded_samples.csv"

START = time.time()

CFG = {
    "minimum_background_correlation": 0.95,
    "maximum_background_mae": 12.0,
    "minimum_background_fraction": 0.15,
    "minimum_background_std": 8.0,
    "phash_distance": 4,
    "dhash_distance": 8,
    "exclude_asymmetric_registration": True
}

cv2.setNumThreads(2)

INPUTS = {
    "original": SPLITS / "ffpp_paired_faces_manifest.csv",
    "recovered": SPLITS / "ffpp_recovered_faces_manifest.csv",
    "videos": SPLITS / "ffpp_video_manifest.csv",
    "external": SPLITS / "external_candidate_manifest.csv"
}

report = {
    "project": "CausalMark-Net",
    "step": "05",
    "status": "RUNNING",
    "timestamp": datetime.now().isoformat(),
    "configuration": CFG,
    "errors": [],
    "warnings": [],
    "statistics": {}
}

def save_report():

    report["elapsed_minutes"] = round(
        (time.time() - START) / 60, 2
    )

    temp = OUTPUT.with_suffix(".tmp")

    temp.write_text(
        json.dumps(report, indent=4, default=str),
        encoding="utf-8"
    )

    os.replace(temp, OUTPUT)


def heading(message):

    print("\n" + "=" * 75)
    print(message)
    print("=" * 75)


def atomic_csv(dataframe, path):

    temp = path.with_suffix(".tmp")
    dataframe.to_csv(temp, index=False)
    os.replace(temp, path)


save_report()
con = None

try:

    # --------------------------------------------------------
    # 1. Verify preceding stages
    # --------------------------------------------------------

    heading("VERIFYING PREVIOUS STAGES")

    previous = json.loads(
        (REPORTS / "step04r1_recovery_report.json")
        .read_text(encoding="utf-8")
    )

    assert previous["status"] == "STEP04R1_COMPLETED"
    assert not previous["errors"]

    for path in INPUTS.values():
        assert path.exists(), f"Missing input: {path}"

    original = pd.read_csv(
        INPUTS["original"],
        dtype=str,
        keep_default_na=False
    )

    recovered = pd.read_csv(
        INPUTS["recovered"],
        dtype=str,
        keep_default_na=False
    )

    videos = pd.read_csv(
        INPUTS["videos"],
        dtype=str,
        keep_default_na=False
    )

    external = pd.read_csv(
        INPUTS["external"],
        dtype=str,
        keep_default_na=False
    )

    original["processing_origin"] = "STEP04"
    recovered["processing_origin"] = "STEP04R1"

    original["fake_frame_index"] = original["frame_index"]
    original["registration_mode"] = "SHARED_NATIVE_CROP"

    pairs = pd.concat(
        [original, recovered],
        ignore_index=True,
        sort=False
    ).fillna("")


    # ========================================================
    # STEP 05R PATCH: CANONICAL SOURCE IDENTIFIERS
    # ========================================================

    print("\nVERIFYING CANONICAL SOURCE IDENTIFIERS")

    canonical_fake = {
        f"{row.category}/{row.video_id}": row
        for row in videos.itertuples(index=False)
        if row.category != "original"
    }

    canonical_original = {
        row.video_id: row
        for row in videos.itertuples(index=False)
        if row.category == "original"
    }

    def equivalent_id(a, b):

        a = str(a).strip()
        b = str(b).strip()

        if a == b:
            return True

        if a.isdigit() and b.isdigit():
            return int(a) == int(b)

        return False

    corrections = {
        "target_id": 0,
        "donor_id": 0,
        "source_group": 0
    }

    contradictions = []

    for idx, row in pairs.iterrows():

        video_key = row["video_key"]

        canonical = canonical_fake.get(video_key)

        if canonical is None:

            contradictions.append({
                "pair_id": row["pair_id"],
                "video_key": video_key,
                "reason": "UNKNOWN_VIDEO_KEY"
            })

            continue

        if row["split"] != canonical.split:

            contradictions.append({
                "pair_id": row["pair_id"],
                "reason": "SPLIT_MISMATCH",
                "observed": row["split"],
                "expected": canonical.split
            })

            continue

        if row["method"] != canonical.category:

            contradictions.append({
                "pair_id": row["pair_id"],
                "reason": "MANIPULATION_METHOD_MISMATCH"
            })

            continue

        valid_mapping = True

        for field in [
            "target_id",
            "donor_id",
            "source_group"
        ]:

            observed = str(row[field]).strip()
            expected = str(
                getattr(canonical, field)
            ).strip()

            if not equivalent_id(observed, expected):

                contradictions.append({
                    "pair_id": row["pair_id"],
                    "field": field,
                    "observed": observed,
                    "expected": expected,
                    "reason": "GENUINE_METADATA_CONFLICT"
                })

                valid_mapping = False

        if not valid_mapping:
            continue

        # Confirm that both original source videos
        # belong to the canonical partition.

        target = canonical_original.get(
            canonical.target_id
        )

        donor = canonical_original.get(
            canonical.donor_id
        )

        if target is None or donor is None:

            contradictions.append({
                "pair_id": row["pair_id"],
                "reason": "MISSING_SOURCE_VIDEO"
            })

            continue

        if (
            target.split != canonical.split
            or donor.split != canonical.split
            or target.source_group != canonical.source_group
            or donor.source_group != canonical.source_group
        ):

            contradictions.append({
                "pair_id": row["pair_id"],
                "reason": "SOURCE_PARTITION_CONFLICT"
            })

            continue

        # Correct formatting only, not source identity.

        for field in [
            "target_id",
            "donor_id",
            "source_group"
        ]:

            expected = str(
                getattr(canonical, field)
            )

            if str(row[field]) != expected:

                pairs.at[idx, field] = expected
                corrections[field] += 1

    report["step05r_identifier_repair"] = {
        "formatting_corrections": corrections,
        "metadata_conflict_count": len(contradictions),
        "conflict_examples": contradictions[:30],
        "original_manifests_modified": False
    }

    save_report()

    if contradictions:

        raise RuntimeError(
            f"{len(contradictions)} genuine metadata "
            "conflicts require investigation. "
            "Details are saved in the report."
        )

    print("Formatting corrections:", corrections)
    print("Genuine metadata conflicts: 0")

    print(
        "CANONICAL SOURCE IDENTIFIER VERIFICATION PASSED"
    )

    # ========================================================
    # END STEP 05R PATCH
    # ========================================================


    assert len(pairs) == previous["total_candidate_frame_pairs"]
    assert pairs["pair_id"].is_unique

    assert (
        pairs.groupby("source_group")["split"]
        .nunique().max() == 1
    )

    assert len(external) == 40000

    report["statistics"]["input_frame_pairs"] = len(pairs)
    report["statistics"]["external_images"] = len(external)

    print("Candidate frame pairs:", len(pairs))
    print("External candidate images:", len(external))

    save_report()

    # --------------------------------------------------------
    # 2. Persistent checkpoint database
    # --------------------------------------------------------

    heading("INITIALIZING RESUMABLE AUDIT")

    signature = hashlib.sha256(
        json.dumps(CFG, sort_keys=True).encode()
        + b"".join(
            path.read_bytes()
            for path in INPUTS.values()
        )
    ).hexdigest()

    con = sqlite3.connect(DB, timeout=120)
    con.row_factory = sqlite3.Row

    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")

    con.executescript("""
    CREATE TABLE IF NOT EXISTS configuration (
        id INTEGER PRIMARY KEY,
        signature TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS image_audit (
        path TEXT PRIMARY KEY,
        expected_hash TEXT,
        size_bytes INTEGER,
        mtime_ns INTEGER,
        valid INTEGER,
        file_hash TEXT,
        pixel_hash TEXT,
        phash TEXT,
        dhash TEXT,
        width INTEGER,
        height INTEGER,
        error TEXT
    );

    CREATE TABLE IF NOT EXISTS alignment_audit (
        pair_id TEXT PRIMARY KEY,
        accepted INTEGER,
        correlation REAL,
        mae REAL,
        background_fraction REAL,
        reason TEXT
    );
    """)

    existing = con.execute(
        "SELECT signature FROM configuration WHERE id=1"
    ).fetchone()

    if existing is None:

        con.execute(
            "INSERT INTO configuration VALUES (1, ?)",
            (signature,)
        )

    else:

        assert existing["signature"] == signature, (
            "Input manifests or audit configuration changed. "
            "Preserve this database and review the changes."
        )

    con.commit()

    # --------------------------------------------------------
    # 3. Image fingerprints
    # --------------------------------------------------------

    def file_sha256(raw):
        return hashlib.sha256(raw).hexdigest()


    def bits_to_integer(bits):

        value = 0

        for bit in bits.flatten():
            value = (value << 1) | int(bit)

        return value


    def perceptual_hash(image):

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        small = cv2.resize(
            gray, (32, 32),
            interpolation=cv2.INTER_AREA
        ).astype(np.float32)

        coefficients = cv2.dct(small)[:8, :8].flatten()

        median = np.median(coefficients[1:])

        bits = coefficients > median
        bits[0] = False

        return bits_to_integer(bits)


    def difference_hash(image):

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        small = cv2.resize(
            gray, (9, 8),
            interpolation=cv2.INTER_AREA
        )

        return bits_to_integer(
            small[:, 1:] > small[:, :-1]
        )


    def audit_image(path, expected_hash):

        path = Path(path)

        size = -1
        mtime = -1

        if path.is_file():

            stat = path.stat()
            size = stat.st_size
            mtime = stat.st_mtime_ns

        cached = con.execute("""
            SELECT * FROM image_audit
            WHERE path=?
        """, (str(path),)).fetchone()

        if cached is not None:

            if (
                cached["expected_hash"] == expected_hash
                and cached["size_bytes"] == size
                and cached["mtime_ns"] == mtime
            ):
                return dict(cached)

        result = {
            "path": str(path),
            "expected_hash": expected_hash,
            "size_bytes": size,
            "mtime_ns": mtime,
            "valid": 0,
            "file_hash": None,
            "pixel_hash": None,
            "phash": None,
            "dhash": None,
            "width": None,
            "height": None,
            "error": None
        }

        try:

            raw = path.read_bytes()

            digest = file_sha256(raw)

            if digest != expected_hash:

                raise ValueError(
                    "Original payload hash mismatch"
                )

            image = cv2.imdecode(
                np.frombuffer(raw, np.uint8),
                cv2.IMREAD_COLOR
            )

            if image is None:
                raise ValueError("Image decoding failed")

            height, width = image.shape[:2]

            if min(height, width) < 32:
                raise ValueError("Image too small")

            pixel_hash = hashlib.sha256(
                str(image.shape).encode()
                + image.tobytes()
            ).hexdigest()

            result.update({
                "valid": 1,
                "file_hash": digest,
                "pixel_hash": pixel_hash,
                "phash": f"{perceptual_hash(image):016x}",
                "dhash": f"{difference_hash(image):016x}",
                "width": width,
                "height": height
            })

        except Exception as exc:

            result["error"] = str(exc)

        con.execute("""
            INSERT OR REPLACE INTO image_audit
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, tuple(result.values()))

        return result

    # --------------------------------------------------------
    # 4. Build image audit inventory
    # --------------------------------------------------------

    heading("VERIFYING IMAGES AND COMPUTING FINGERPRINTS")

    image_inventory = {}

    for row in pairs.itertuples(index=False):

        for path, digest in [
            (row.real_path, row.real_sha256),
            (row.fake_path, row.fake_sha256)
        ]:

            if path in image_inventory:
                assert image_inventory[path] == digest

            image_inventory[path] = digest

    for row in external.itertuples(index=False):

        if row.local_path in image_inventory:

            assert (
                image_inventory[row.local_path]
                == row.sha256
            )

        image_inventory[row.local_path] = row.sha256

    fingerprints = {}

    for i, (path, digest) in enumerate(
        tqdm(
            image_inventory.items(),
            total=len(image_inventory),
            desc="Image integrity audit"
        ),
        start=1
    ):

        fingerprints[path] = audit_image(
            path, digest
        )

        if i % 500 == 0:

            con.commit()

            report["statistics"]["images_audited"] = i
            save_report()

    con.commit()

    invalid_paths = {
        path
        for path, item in fingerprints.items()
        if not item["valid"]
    }

    report["statistics"]["images_audited"] = len(fingerprints)
    report["statistics"]["invalid_images"] = len(invalid_paths)

    report["invalid_image_examples"] = [
        {
            "path": p,
            "error": fingerprints[p]["error"]
        }
        for p in sorted(invalid_paths)[:20]
    ]

    save_report()

    # --------------------------------------------------------
    # 5. Temporal and geometric alignment screening
    # --------------------------------------------------------

    heading("SCREENING SOURCE FRAME ALIGNMENT")

    original_map = {
        row.video_id: row
        for row in videos.itertuples(index=False)
        if row.category == "original"
    }

    fake_map = {
        f"{row.category}/{row.video_id}": row
        for row in videos.itertuples(index=False)
        if row.category != "original"
    }


    def read_frame(cap, index):

        if index < 0:
            return None

        cap.set(
            cv2.CAP_PROP_POS_FRAMES, index
        )

        valid, frame = cap.read()

        return (
            frame if valid and frame is not None
            else None
        )


    def background_alignment(real, fake, row):

        if real is None or fake is None:

            return 0, None, None, None, "DECODE_FAILURE"

        if real.shape != fake.shape:

            return 0, None, None, None, "RESOLUTION_MISMATCH"

        height, width = real.shape[:2]

        x = int(float(row.crop_x))
        y = int(float(row.crop_y))
        w = int(float(row.crop_width))
        h = int(float(row.crop_height))

        if (
            x < 0 or y < 0
            or x + w > width
            or y + h > height
            or min(w, h) <= 0
        ):

            return 0, None, None, None, "INVALID_CROP"

        scale = min(1.0, 320 / max(height, width))

        out_w = max(1, round(width * scale))
        out_h = max(1, round(height * scale))

        a = cv2.resize(
            cv2.cvtColor(real, cv2.COLOR_BGR2GRAY),
            (out_w, out_h),
            interpolation=cv2.INTER_AREA
        )

        b = cv2.resize(
            cv2.cvtColor(fake, cv2.COLOR_BGR2GRAY),
            (out_w, out_h),
            interpolation=cv2.INTER_AREA
        )

        mask = np.ones(
            (out_h, out_w),
            dtype=bool
        )

        # Exclude the entire facial crop plus a small margin.
        margin = max(2, round(0.05 * max(w, h) * scale))

        x1 = max(0, int(x * scale) - margin)
        y1 = max(0, int(y * scale) - margin)

        x2 = min(
            out_w,
            int(np.ceil((x + w) * scale)) + margin
        )

        y2 = min(
            out_h,
            int(np.ceil((y + h) * scale)) + margin
        )

        mask[y1:y2, x1:x2] = False

        fraction = float(mask.mean())

        if (
            fraction < CFG["minimum_background_fraction"]
            or mask.sum() < 1000
        ):

            return (
                0, None, None, fraction,
                "INSUFFICIENT_BACKGROUND"
            )

        a = a[mask].astype(np.float32)
        b = b[mask].astype(np.float32)

        if min(a.std(), b.std()) < CFG["minimum_background_std"]:

            return (
                0, None, None, fraction,
                "LOW_BACKGROUND_TEXTURE"
            )

        corr = float(np.corrcoef(a, b)[0, 1])
        mae = float(np.abs(a-b).mean())

        accepted = (
            np.isfinite(corr)
            and corr >= CFG["minimum_background_correlation"]
            and mae <= CFG["maximum_background_mae"]
        )

        return (
            int(accepted),
            corr,
            mae,
            fraction,
            "PASS_BACKGROUND_SCREEN"
            if accepted
            else "BACKGROUND_ALIGNMENT_FAILURE"
        )


    cached_alignment = {
        row["pair_id"]: dict(row)
        for row in con.execute(
            "SELECT * FROM alignment_audit"
        )
    }

    by_video = pairs.groupby("video_key")

    for video_key, group in tqdm(
        by_video,
        total=by_video.ngroups,
        desc="Source frame alignment"
    ):

        pending = group[
            ~group["pair_id"].isin(cached_alignment)
        ]

        if pending.empty:
            continue

        fake_video = fake_map[video_key]

        real_video = original_map[
            fake_video.target_id
        ]

        real_cap = cv2.VideoCapture(
            real_video.path
        )

        fake_cap = cv2.VideoCapture(
            fake_video.path
        )

        try:

            for row in pending.itertuples(index=False):

                assert row.target_id == fake_video.target_id
                assert row.split == fake_video.split
                assert row.source_group == fake_video.source_group
                assert row.split == real_video.split

                # Exclude class-asymmetric geometric warping
                # from the primary research benchmark.

                if row.registration_mode not in {
                    "IDENTITY",
                    "SHARED_NATIVE_CROP"
                }:

                    result = (
                        0, None, None, None,
                        "ASYMMETRIC_RESAMPLING_EXCLUDED"
                    )

                elif not (
                    real_cap.isOpened()
                    and fake_cap.isOpened()
                ):

                    result = (
                        0, None, None, None,
                        "VIDEO_OPEN_FAILED"
                    )

                else:

                    real = read_frame(
                        real_cap,
                        int(float(row.frame_index))
                    )

                    fake = read_frame(
                        fake_cap,
                        int(float(row.fake_frame_index))
                    )

                    result = background_alignment(
                        real, fake, row
                    )

                con.execute("""
                    INSERT OR REPLACE
                    INTO alignment_audit
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (row.pair_id, *result))

        finally:

            real_cap.release()
            fake_cap.release()

        con.commit()

    alignment = pd.read_sql_query(
        "SELECT * FROM alignment_audit",
        con
    )

    assert len(alignment) == len(pairs)

    report["alignment_screen"] = (
        alignment["reason"].value_counts().to_dict()
    )

    print(report["alignment_screen"])

    save_report()

    # --------------------------------------------------------
    # 6. Build domain-level fingerprint records
    # --------------------------------------------------------

    heading("PREPARING CROSS-PARTITION LEAKAGE SCREEN")

    records = []

    for row in pairs.itertuples(index=False):

        for label, path in [
            (0, row.real_path),
            (1, row.fake_path)
        ]:

            if path in invalid_paths:
                continue

            records.append({
                "sample_id": row.pair_id,
                "path": path,
                "domain": f"FFPP_{row.split}",
                "kind": "ffpp",
                "label": label,
                "pixel_hash": fingerprints[path]["pixel_hash"],
                "phash": fingerprints[path]["phash"],
                "dhash": fingerprints[path]["dhash"]
            })

    for row in external.itertuples(index=False):

        if row.local_path in invalid_paths:
            continue

        records.append({
            "sample_id": row.sha256,
            "path": row.local_path,
            "domain": row.dataset,
            "kind": "external",
            "label": int(row.label),
            "pixel_hash": fingerprints[row.local_path]["pixel_hash"],
            "phash": fingerprints[row.local_path]["phash"],
            "dhash": fingerprints[row.local_path]["dhash"]
        })

    excluded_pairs = defaultdict(set)
    excluded_external = defaultdict(set)

    leakage_counts = Counter()


    def exclude(record, reason):

        target = (
            excluded_pairs
            if record["kind"] == "ffpp"
            else excluded_external
        )

        target[record["sample_id"]].add(reason)


    def handle_overlap(left, right, reason):

        if left["domain"] == right["domain"]:
            return

        leakage_counts[
            (
                min(left["domain"], right["domain"]),
                max(left["domain"], right["domain"]),
                reason
            )
        ] += 1

        if (
            left["kind"] == "ffpp"
            and right["kind"] == "ffpp"
        ):

            exclude(left, reason)
            exclude(right, reason)

        else:

            # Preserve FF++ development partitions.
            # Quarantine external matches only.

            if left["kind"] == "external":
                exclude(left, reason)

            if right["kind"] == "external":
                exclude(right, reason)

    # --------------------------------------------------------
    # 7. Exact decoded-pixel overlap
    # --------------------------------------------------------

    heading("EXACT PIXEL-LEVEL DUPLICATE SCREEN")

    exact_groups = defaultdict(list)

    for row in records:

        exact_groups[row["pixel_hash"]].append(row)

    conflicting_pixel_groups = 0

    for group in exact_groups.values():

        domains = defaultdict(list)

        for row in group:
            domains[row["domain"]].append(row)

        if len({row["label"] for row in group}) > 1:

            conflicting_pixel_groups += 1

            for row in group:

                exclude(
                    row, "EXACT_PIXEL_LABEL_CONFLICT"
                )

        if len(domains) > 1:

            domain_names = sorted(domains)

            for i, a in enumerate(domain_names):

                for b in domain_names[i+1:]:

                    for left in domains[a]:

                        handle_overlap(
                            left,
                            domains[b][0],
                            "EXACT_CROSS_DOMAIN_PIXEL_MATCH"
                        )

                    for right in domains[b]:

                        handle_overlap(
                            domains[a][0],
                            right,
                            "EXACT_CROSS_DOMAIN_PIXEL_MATCH"
                        )

    report["statistics"][
        "conflicting_pixel_groups"
    ] = conflicting_pixel_groups

    # --------------------------------------------------------
    # 8. Perceptual near-duplicate screening
    # --------------------------------------------------------

    heading("PERCEPTUAL CROSS-DOMAIN OVERLAP SCREEN")

    # A 64-bit pHash is divided into five bands.
    # With Hamming distance <=4, at least one band
    # must match exactly.

    BAND_WIDTHS = [13, 13, 13, 13, 12]


    def bands(value):

        offset = 0

        for i, width in enumerate(BAND_WIDTHS):

            mask = (1 << width) - 1

            yield (
                i,
                (value >> offset) & mask
            )

            offset += width


    signatures = defaultdict(list)

    for row in records:

        key = (
            row["domain"],
            int(row["phash"], 16),
            int(row["dhash"], 16)
        )

        signatures[key].append(row)

    keys = list(signatures)
    buckets = defaultdict(list)

    near_signature_matches = 0

    for index, key in enumerate(
        tqdm(keys, desc="Near-duplicate search")
    ):

        domain, ph, dh = key
        candidates = set()

        for band in bands(ph):

            candidates.update(
                buckets.get(band, [])
            )

        for other in candidates:

            other_domain, other_ph, other_dh = keys[other]

            if domain == other_domain:
                continue

            if (
                (ph ^ other_ph).bit_count()
                > CFG["phash_distance"]
            ):
                continue

            if (
                (dh ^ other_dh).bit_count()
                > CFG["dhash_distance"]
            ):
                continue

            near_signature_matches += 1

            other_key = keys[other]

            left_group = signatures[key]
            right_group = signatures[other_key]

            for row in left_group:

                handle_overlap(
                    row,
                    right_group[0],
                    "PERCEPTUAL_CROSS_DOMAIN_MATCH"
                )

            for row in right_group:

                handle_overlap(
                    left_group[0],
                    row,
                    "PERCEPTUAL_CROSS_DOMAIN_MATCH"
                )

        for band in bands(ph):

            buckets[band].append(index)

    report["statistics"][
        "near_duplicate_signature_matches"
    ] = near_signature_matches

    report["cross_domain_screening_counts"] = [
        {
            "domain_a": a,
            "domain_b": b,
            "reason": reason,
            "flagging_events": count
        }
        for (a, b, reason), count
        in sorted(leakage_counts.items())
    ]

    # --------------------------------------------------------
    # 9. Consolidate all exclusions
    # --------------------------------------------------------

    heading("CONSOLIDATING QUALITY AND LEAKAGE EXCLUSIONS")

    for row in pairs.itertuples(index=False):

        if (
            row.real_path in invalid_paths
            or row.fake_path in invalid_paths
        ):

            excluded_pairs[row.pair_id].add(
                "IMAGE_INTEGRITY_FAILURE"
            )

    for row in alignment.itertuples(index=False):

        if not row.accepted:

            excluded_pairs[row.pair_id].add(
                row.reason
            )

    for row in external.itertuples(index=False):

        if row.local_path in invalid_paths:

            excluded_external[row.sha256].add(
                "IMAGE_INTEGRITY_FAILURE"
            )

    valid_pairs = pairs[
        ~pairs["pair_id"].isin(excluded_pairs)
    ].copy()

    valid_pairs = valid_pairs.merge(
        alignment,
        on="pair_id",
        how="left",
        validate="one_to_one"
    )

    assert valid_pairs["pair_id"].is_unique

    assert (
        valid_pairs.groupby("source_group")["split"]
        .nunique().max() == 1
    )

    assert valid_pairs["accepted"].eq(1).all()

    valid_pairs["benchmark_role"] = (
        "PRIMARY_FFPP_PAIRED_CANDIDATE"
    )

    valid_external = external[
        ~external["sha256"].isin(excluded_external)
    ].copy()

    valid_external["benchmark_role"] = (
        "EXTERNAL_IMAGE_LEVEL_CANDIDATE"
    )

    # Keep external candidate sets class balanced
    # with deterministic, model-independent sampling.

    balanced_parts = []

    for dataset, group in valid_external.groupby("dataset"):

        real = group[group["label"] == "0"].copy()
        fake = group[group["label"] == "1"].copy()

        n = min(len(real), len(fake))

        if n == 0:

            report["warnings"].append(
                f"{dataset}: no balanced external subset."
            )

            continue

        def ranking(value):

            return hashlib.sha256(
                f"42|{value}".encode()
            ).hexdigest()

        real["_rank"] = real["sha256"].map(ranking)
        fake["_rank"] = fake["sha256"].map(ranking)

        balanced_parts.extend([
            real.sort_values("_rank").head(n).drop(
                columns="_rank"
            ),
            fake.sort_values("_rank").head(n).drop(
                columns="_rank"
            )
        ])

    if balanced_parts:

        final_external = pd.concat(
            balanced_parts,
            ignore_index=True
        )

    else:

        final_external = valid_external.iloc[:0].copy()

    # --------------------------------------------------------
    # 10. Audit exclusions and export manifests
    # --------------------------------------------------------

    exclusions = []

    for sample_id, reasons in excluded_pairs.items():

        exclusions.append({
            "type": "ffpp_pair",
            "sample_id": sample_id,
            "reasons": ";".join(sorted(reasons))
        })

    for sample_id, reasons in excluded_external.items():

        exclusions.append({
            "type": "external_image",
            "sample_id": sample_id,
            "reasons": ";".join(sorted(reasons))
        })

    exclusion_df = pd.DataFrame(
        exclusions,
        columns=["type", "sample_id", "reasons"]
    )

    assert (
        len(valid_pairs) + len(excluded_pairs)
        == len(pairs)
    )

    assert (
        len(valid_external) + len(excluded_external)
        == len(external)
    )

    assert final_external["sha256"].is_unique

    # Check that each FF++ partition still contains
    # all four manipulation methods.

    expected_methods = {
        "Deepfakes",
        "Face2Face",
        "FaceSwap",
        "NeuralTextures"
    }

    for split in ["train", "val", "test"]:

        subset = valid_pairs[
            valid_pairs["split"] == split
        ]

        assert not subset.empty

        if set(subset["method"]) != expected_methods:

            raise RuntimeError(
                f"{split}: manipulation coverage incomplete"
            )

    atomic_csv(valid_pairs, FINAL_PAIRS)
    atomic_csv(final_external, FINAL_EXTERNAL)
    atomic_csv(exclusion_df, EXCLUSIONS)

    # --------------------------------------------------------
    # 11. Final benchmark statistics
    # --------------------------------------------------------

    heading("FINAL DATASET QUALITY VERIFICATION")

    report["statistics"].update({
        "input_frame_pairs": len(pairs),
        "retained_frame_pairs": len(valid_pairs),
        "excluded_frame_pairs": len(excluded_pairs),
        "retained_unique_real_images": (
            valid_pairs["real_sha256"].nunique()
        ),
        "retained_unique_fake_images": (
            valid_pairs["fake_sha256"].nunique()
        ),
        "image_records_in_pairs": len(valid_pairs) * 2,
        "external_images_before_screening": len(external),
        "external_images_after_screening": len(valid_external),
        "external_images_after_balancing": len(final_external)
    })

    report["ffpp_distribution"] = (
        valid_pairs.groupby(["split", "method"])
        .size()
        .reset_index(name="frame_pairs")
        .to_dict("records")
    )

    report["ffpp_source_group_distribution"] = (
        valid_pairs.groupby("split")["source_group"]
        .nunique()
        .reset_index(name="source_groups")
        .to_dict("records")
    )

    report["ffpp_video_coverage"] = (
        valid_pairs.groupby(["split", "method"])["video_key"]
        .nunique()
        .reset_index(name="videos")
        .to_dict("records")
    )

    report["external_distribution"] = (
        final_external.groupby(["dataset", "label"])
        .size()
        .reset_index(name="images")
        .to_dict("records")
    )

    report["ffpp_exclusion_reasons"] = dict(
        Counter(
            reason
            for reasons in excluded_pairs.values()
            for reason in reasons
        )
    )

    report["external_exclusion_reasons"] = dict(
        Counter(
            reason
            for reasons in excluded_external.values()
            for reason in reasons
        )
    )

    report["manifests"] = {
        "ffpp_pairs": str(FINAL_PAIRS),
        "external_candidates": str(FINAL_EXTERNAL),
        "exclusions": str(EXCLUSIONS)
    }

    report["manifest_sha256"] = {
        "ffpp_pairs": file_sha256(
            FINAL_PAIRS.read_bytes()
        ),
        "external_candidates": file_sha256(
            FINAL_EXTERNAL.read_bytes()
        )
    }

    report["scientific_constraints"] = {
        "image_payload_integrity_screened": True,
        "decoded_pixel_duplicates_screened": True,
        "perceptual_near_duplicate_screen_performed": True,
        "source_group_partitions_preserved": True,
        "primary_asymmetric_registration_excluded": True,
        "background_alignment_screen_performed": True,
        "temporal_alignment_certified": False,
        "identity_disjointness_certified": False,
        "external_source_independence_certified": False,
        "external_manipulation_labels_available": False,
        "external_licensing_verified": False,
        "external_data_used_for_training": False,
        "watermark_generation_performed": False,
        "model_training_performed": False,
        "original_datasets_modified": False
    }

    report["status"] = (
        "STEP05_COMPLETED"
        if not report["warnings"]
        else "COMPLETED_WITH_WARNINGS"
    )

except KeyboardInterrupt:

    report["status"] = "PAUSED_BY_USER"

    print(
        "Paused. Rerun the same cell to resume "
        "the image and alignment audits."
    )

except Exception as e:

    report["status"] = "STOPPED_WITH_ERROR"
    report["errors"].append(repr(e))
    report['error_traceback'] = __import__('traceback').format_exc()

    print("ERROR:", repr(e))

finally:

    if con is not None:

        con.commit()
        con.close()

    save_report()

    heading("STEP 05 EXECUTION SUMMARY")

    print("Status:", report["status"])

    for key, value in report["statistics"].items():

        print(f"{key:40s}: {value}")

    print("Warnings:", len(report["warnings"]))
    print("Errors:", len(report["errors"]))
    print("Elapsed minutes:", report["elapsed_minutes"])
    print("Report:", OUTPUT)