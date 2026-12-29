
import cv2
import pywt
import hashlib
import numpy as np

IMAGE_SIZE = 256
PAYLOAD_BITS = 32

METHODS = {
    "visible_text": "visible_overlay",
    "visible_logo": "visible_overlay",
    "visible_tiled": "visible_overlay",

    "lsb_direct": "spatial_lsb",
    "lsb_parity": "spatial_lsb",

    "dct_qim": "block_dct",
    "dct_order": "block_dct",

    "dwt_qim": "haar_wavelet",
    "dwt_order": "haar_wavelet"
}

SEEN_METHODS = [
    name for name, family in METHODS.items()
    if family != "haar_wavelet"
]

HELDOUT_METHODS = [
    name for name, family in METHODS.items()
    if family == "haar_wavelet"
]

STRENGTHS = [1, 2, 3]


def stable_seed(*items):

    text = "|".join(map(str, items))

    return int.from_bytes(
        hashlib.sha256(
            text.encode("utf-8")
        ).digest()[:8],
        "big"
    )


def expected_payload(seed):

    rng = np.random.default_rng(
        stable_seed("payload", seed)
    )

    return rng.integers(
        0, 2,
        size=PAYLOAD_BITS,
        dtype=np.uint8
    )


def payload_hex(seed):

    return np.packbits(
        expected_payload(seed)
    ).tobytes().hex()


def load_rgb(path):

    from pathlib import Path

    raw = Path(path).read_bytes()

    image = cv2.imdecode(
        np.frombuffer(raw, np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            f"Cannot decode image: {path}"
        )

    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    if image.shape != (256, 256, 3):

        raise ValueError(
            f"Expected prepared 256x256 RGB image: "
            f"{path}, shape={image.shape}"
        )

    return image


def validate_image(image):

    if image.dtype != np.uint8:
        raise TypeError("Image must be uint8")

    if image.shape != (256, 256, 3):
        raise ValueError(
            "Expected RGB image of shape 256x256x3"
        )


def location_rng(seed, method):

    return np.random.default_rng(
        stable_seed("locations", method, seed)
    )


def repeated_payload(seed, repeats):

    return np.tile(
        expected_payload(seed),
        repeats
    )


def recover_majority(bits):

    bits = np.asarray(
        bits, dtype=np.uint8
    ).reshape(-1, PAYLOAD_BITS)

    return (
        bits.mean(axis=0) >= 0.5
    ).astype(np.uint8)


# ------------------------------------------------------------
# Visible watermark family
# ------------------------------------------------------------

def visible_embed(image, method, strength, seed):

    alpha = {
        1: 0.18,
        2: 0.35,
        3: 0.55
    }[strength]

    opacity_mask = np.zeros(
        (256, 256), dtype=np.uint8
    )

    overlay = np.zeros(
        (256, 256), dtype=np.uint8
    )

    rng = location_rng(seed, method)

    font = cv2.FONT_HERSHEY_SIMPLEX

    token = payload_hex(seed).upper()

    text_value = "CWIB " + token

    def draw_text(text, x, y, scale=0.42):

        cv2.putText(
            opacity_mask,
            text,
            (x, y),
            font,
            scale,
            255,
            3,
            cv2.LINE_AA
        )

        cv2.putText(
            overlay,
            text,
            (x, y),
            font,
            scale,
            0,
            3,
            cv2.LINE_AA
        )

        cv2.putText(
            overlay,
            text,
            (x, y),
            font,
            scale,
            255,
            1,
            cv2.LINE_AA
        )

    if method == "visible_text":

        width = cv2.getTextSize(
            text_value, font, 0.42, 3
        )[0][0]

        x = int(
            rng.integers(8, 249 - width)
        )

        y = int(
            rng.integers(25, 240)
        )

        draw_text(text_value, x, y)

    elif method == "visible_tiled":

        locations = [
            (12, 35),
            (12, 120),
            (12, 205),
            (135, 75),
            (135, 165)
        ]

        for x, y in locations:
            draw_text(token, x, y, 0.42)

    elif method == "visible_logo":

        bits = expected_payload(seed).reshape(4, 8)

        size = 7

        x = int(rng.integers(8, 192))
        y = int(rng.integers(8, 220))

        cv2.rectangle(
            opacity_mask,
            (x - 2, y - 2),
            (x + 58, y + 30),
            255, -1
        )

        cv2.rectangle(
            overlay,
            (x - 2, y - 2),
            (x + 58, y + 30),
            20, -1
        )

        for r in range(4):

            for c in range(8):

                value = (
                    240 if bits[r, c] else 35
                )

                cv2.rectangle(
                    overlay,
                    (x + c * size, y + r * size),
                    (
                        x + c * size + size - 1,
                        y + r * size + size - 1
                    ),
                    value,
                    -1
                )

    else:

        raise ValueError(method)

    a = (
        opacity_mask.astype(np.float32)
        / 255.0
        * alpha
    )[:, :, None]

    result = (
        image.astype(np.float32) * (1 - a)
        + overlay[:, :, None].astype(np.float32) * a
    )

    return np.clip(
        np.rint(result), 0, 255
    ).astype(np.uint8)


# ------------------------------------------------------------
# Spatial LSB embedding
# ------------------------------------------------------------

def spatial_plan(method, strength, seed):

    repeats = {
        1: 9,
        2: 17,
        3: 33
    }[strength]

    bits = repeated_payload(
        seed, repeats
    )

    rng = location_rng(seed, method)

    positions = rng.choice(
        256 * 256,
        size=len(bits),
        replace=False
    )

    return positions, bits


def spatial_embed(image, method, strength, seed):

    output = image.copy()

    pixels = output.reshape(-1, 3)

    positions, bits = spatial_plan(
        method, strength, seed
    )

    if method == "lsb_direct":

        pixels[positions, 2] = (
            pixels[positions, 2] & 254
        ) | bits

    elif method == "lsb_parity":

        desired = (
            bits
            ^ (pixels[positions, 0] & 1)
            ^ (pixels[positions, 1] & 1)
        )

        pixels[positions, 2] = (
            pixels[positions, 2] & 254
        ) | desired

    return output


def spatial_decode(image, method, strength, seed):

    pixels = image.reshape(-1, 3)

    positions, _ = spatial_plan(
        method, strength, seed
    )

    if method == "lsb_direct":

        bits = pixels[positions, 2] & 1

    else:

        bits = (
            (pixels[positions, 0] & 1)
            ^ (pixels[positions, 1] & 1)
            ^ (pixels[positions, 2] & 1)
        )

    return recover_majority(bits)


# ------------------------------------------------------------
# Quantization and coefficient-order primitives
# ------------------------------------------------------------

def qim_embed(value, bit, step):

    index = (
        2 * np.rint(
            (value / step - bit) / 2
        ) + bit
    )

    return float(index * step)


def qim_decode(value, step):

    return int(
        np.rint(value / step)
    ) & 1


def order_embed(a, b, bit, margin):

    direction = 1 if bit else -1

    gap = direction * (a - b)

    if gap >= margin:
        return a, b

    delta = (
        direction * (margin - gap) / 2
    )

    return a + delta, b - delta


# ------------------------------------------------------------
# DCT frequency-domain watermarking
# ------------------------------------------------------------

def dct_plan(method, seed):

    bits = repeated_payload(
        seed, 9
    )

    rng = location_rng(seed, method)

    positions = rng.choice(
        32 * 32,
        size=len(bits),
        replace=False
    )

    return positions, bits


def dct_embed(image, method, strength, seed):

    step = {
        1: 12.0,
        2: 20.0,
        3: 32.0
    }[strength]

    output = image.copy()

    channel = output[:, :, 2].astype(
        np.float32
    )

    positions, bits = dct_plan(
        method, seed
    )

    for pos, bit in zip(positions, bits):

        r, c = divmod(
            int(pos), 32
        )

        y = r * 8
        x = c * 8

        block = channel[
            y:y+8, x:x+8
        ].copy()

        coeff = cv2.dct(block)

        if method == "dct_qim":

            coeff[2, 3] = qim_embed(
                coeff[2, 3],
                int(bit),
                step
            )

        else:

            coeff[2, 3], coeff[3, 2] = order_embed(
                coeff[2, 3],
                coeff[3, 2],
                int(bit),
                step
            )

        channel[
            y:y+8, x:x+8
        ] = cv2.idct(coeff)

    output[:, :, 2] = np.clip(
        np.rint(channel),
        0, 255
    ).astype(np.uint8)

    return output


def dct_decode(image, method, strength, seed):

    step = {
        1: 12.0,
        2: 20.0,
        3: 32.0
    }[strength]

    channel = image[:, :, 2].astype(
        np.float32
    )

    positions, _ = dct_plan(
        method, seed
    )

    bits = []

    for pos in positions:

        r, c = divmod(
            int(pos), 32
        )

        block = channel[
            r*8:r*8+8,
            c*8:c*8+8
        ].copy()

        coeff = cv2.dct(block)

        if method == "dct_qim":

            bit = qim_decode(
                coeff[2, 3],
                step
            )

        else:

            bit = int(
                coeff[2, 3] >= coeff[3, 2]
            )

        bits.append(bit)

    return recover_majority(bits)


# ------------------------------------------------------------
# Held-out Haar wavelet watermark family
# ------------------------------------------------------------

def dwt_plan(method, seed):

    bits = repeated_payload(
        seed, 9
    )

    rng = location_rng(seed, method)

    positions = rng.choice(
        128 * 128,
        size=len(bits),
        replace=False
    )

    return positions, bits


def dwt_embed(image, method, strength, seed):

    step = {
        1: 10.0,
        2: 18.0,
        3: 28.0
    }[strength]

    output = image.copy()

    channel = image[:, :, 2].astype(
        np.float64
    )

    low, (horizontal, vertical, diagonal) = (
        pywt.dwt2(
            channel,
            "haar",
            mode="periodization"
        )
    )

    positions, bits = dwt_plan(
        method, seed
    )

    for pos, bit in zip(positions, bits):

        r, c = divmod(
            int(pos), 128
        )

        if method == "dwt_qim":

            horizontal[r, c] = qim_embed(
                horizontal[r, c],
                int(bit),
                step
            )

        else:

            horizontal[r, c], vertical[r, c] = (
                order_embed(
                    horizontal[r, c],
                    vertical[r, c],
                    int(bit),
                    step
                )
            )

    restored = pywt.idwt2(
        (
            low,
            (horizontal, vertical, diagonal)
        ),
        "haar",
        mode="periodization"
    )

    output[:, :, 2] = np.clip(
        np.rint(restored),
        0, 255
    ).astype(np.uint8)

    return output


def dwt_decode(image, method, strength, seed):

    step = {
        1: 10.0,
        2: 18.0,
        3: 28.0
    }[strength]

    _, (horizontal, vertical, _) = pywt.dwt2(
        image[:, :, 2].astype(np.float64),
        "haar",
        mode="periodization"
    )

    positions, _ = dwt_plan(
        method, seed
    )

    bits = []

    for pos in positions:

        r, c = divmod(
            int(pos), 128
        )

        if method == "dwt_qim":

            bit = qim_decode(
                horizontal[r, c],
                step
            )

        else:

            bit = int(
                horizontal[r, c] >= vertical[r, c]
            )

        bits.append(bit)

    return recover_majority(bits)


# ------------------------------------------------------------
# Unified embedding and decoding interfaces
# ------------------------------------------------------------

def embed_watermark(
    image,
    method,
    strength,
    seed
):

    validate_image(image)

    if method not in METHODS:
        raise ValueError(method)

    if strength not in STRENGTHS:
        raise ValueError(strength)

    family = METHODS[method]

    if family == "visible_overlay":

        result = visible_embed(
            image, method, strength, seed
        )

    elif family == "spatial_lsb":

        result = spatial_embed(
            image, method, strength, seed
        )

    elif family == "block_dct":

        result = dct_embed(
            image, method, strength, seed
        )

    elif family == "haar_wavelet":

        result = dwt_embed(
            image, method, strength, seed
        )

    else:

        raise ValueError(family)

    validate_image(result)

    return result


def decode_watermark(
    image,
    method,
    strength,
    seed
):

    family = METHODS[method]

    if family == "visible_overlay":
        return None

    if family == "spatial_lsb":

        return spatial_decode(
            image, method, strength, seed
        )

    if family == "block_dct":

        return dct_decode(
            image, method, strength, seed
        )

    if family == "haar_wavelet":

        return dwt_decode(
            image, method, strength, seed
        )


def make_quadruplet(
    real_image,
    fake_image,
    method,
    strength,
    seed
):

    validate_image(real_image)
    validate_image(fake_image)

    # Both images receive exactly the same
    # intervention parameters and payload.

    real_marked = embed_watermark(
        real_image,
        method,
        strength,
        seed
    )

    fake_marked = embed_watermark(
        fake_image,
        method,
        strength,
        seed
    )

    return (
        real_image.copy(),
        fake_image.copy(),
        real_marked,
        fake_marked
    )
