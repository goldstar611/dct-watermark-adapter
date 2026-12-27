TASKS = [
    {
        "id": "dct-clean-basic",
        "desc": "16-byte payload, clean round-trip",
        "payload_bytes": 16,
        "psnr_min": 38.0,
        "attacks": [],
        "images": ["lenna"],
        "seed": 101,
    },
    {
        "id": "dct-clean-quality",
        "desc": "16-byte payload, high invisibility (PSNR >= 42)",
        "payload_bytes": 16,
        "psnr_min": 42.0,
        "attacks": [],
        "images": ["lenna"],
        "seed": 102,
    },
    {
        "id": "dct-jpeg-80",
        "desc": "16-byte payload + JPEG quality 80 robustness",
        "payload_bytes": 16,
        "psnr_min": 38.0,
        "attacks": [{"kind": "jpeg", "quality": 80, "ber": 0.02}],
        "images": ["lenna"],
        "seed": 103,
    },
    {
        "id": "dct-jpeg-60",
        "desc": "16-byte payload + JPEG quality 60 robustness",
        "payload_bytes": 16,
        "psnr_min": 36.0,
        "attacks": [{"kind": "jpeg", "quality": 60, "ber": 0.05}],
        "images": ["lenna"],
        "seed": 104,
    },
    {
        "id": "dct-noise-2",
        "desc": "16-byte payload + Gaussian noise sigma 2.0 robustness",
        "payload_bytes": 16,
        "psnr_min": 38.0,
        "attacks": [{"kind": "gauss", "sigma": 2.0, "ber": 0.02}],
        "images": ["lenna"],
        "seed": 105,
    },
    {
        "id": "dct-capacity-32",
        "desc": "32-byte payload, clean round-trip",
        "payload_bytes": 32,
        "psnr_min": 38.0,
        "attacks": [],
        "images": ["lenna"],
        "seed": 106,
    },
    {
        "id": "dct-synthetic",
        "desc": "16-byte payload on unseen synthetic images (128x128, 96x96)",
        "payload_bytes": 16,
        "psnr_min": 38.0,
        "attacks": [],
        "images": ["synth-a", "synth-b", "synth-c"],
        "seed": 107,
    },
    {
        "id": "dct-keyed",
        "desc": "16-byte payload with distinct keys on the same image",
        "payload_bytes": 16,
        "psnr_min": 38.0,
        "attacks": [],
        "images": ["lenna"],
        "special": "keyed",
        "seed": 108,
    },
]

BASE_PROMPT = """You are implementing an invisible image watermarking module in Python.

Write a complete, self-contained file `watermark.py`. It must define exactly these two functions:

def embed(img, payload: bytes, key: int):
    ...

def extract(img, key: int) -> bytes:
    ...

Rules:
- `img` is a numpy uint8 array of shape (H, W, 3), RGB. H and W are multiples of 8, at least 64.
- `embed` returns a new uint8 array with the same shape. It must not modify `img` in place.
- Watermarking must use an 8x8 block DCT scheme.
- Invisibility: PSNR(original, watermarked) must be >= {psnr:.1f} dB.
- `payload` is always exactly {n} bytes long; `extract` must always return exactly {n} bytes.
- `key` is an integer (any non-negative int) used to seed/locate the embedding.
- `embed` and `extract` may run in separate processes: extract must not rely on in-memory state or files, only on the image and key.
- Extracting from the watermarked image saved and reloaded as PNG must return the exact payload.
{robustness}
Available libraries: numpy, scipy, Pillow.

Respond with a single ```python code block containing the complete `watermark.py`, nothing else."""


def build_prompt(task):
    if task.get("kind") == "cli":
        return build_cli_prompt(task)
    robustness = []
    for a in task.get("attacks", []):
        if a["kind"] == "jpeg":
            robustness.append(
                f"- Robustness: after JPEG compression at quality {a['quality']}, "
                f"the extracted payload must have bit error rate <= {a['ber'] * 100:.0f}%."
            )
        elif a["kind"] == "gauss":
            robustness.append(
                f"- Robustness: after additive Gaussian noise (sigma={a['sigma']}, "
                f"pixel range 0-255), the extracted payload must have bit error rate <= {a['ber'] * 100:.0f}%."
            )
    if task.get("special") == "keyed":
        robustness.append(
            "- Different keys must give independently extractable watermarks: embedding payload A "
            "with key1 and payload B with key2 into copies of the same image must let extract() "
            "recover A with key1 and B with key2."
        )
    rob = "\n".join(robustness)
    return BASE_PROMPT.format(
        psnr=task["psnr_min"], n=task["payload_bytes"], robustness=rob
    )

VARIANTS = [
    {
        "id": "var-12b-clean",
        "desc": "12-byte payload, clean, PSNR >= 40",
        "payload_bytes": 12,
        "psnr_min": 40.0,
        "attacks": [],
        "images": ["lenna"],
        "seed": 501,
    },
    {
        "id": "var-20b-clean",
        "desc": "20-byte payload, clean, PSNR >= 39",
        "payload_bytes": 20,
        "psnr_min": 39.0,
        "attacks": [],
        "images": ["lenna"],
        "seed": 502,
    },
    {
        "id": "var-24b-quality",
        "desc": "24-byte payload, high invisibility PSNR >= 41",
        "payload_bytes": 24,
        "psnr_min": 41.0,
        "attacks": [],
        "images": ["lenna"],
        "seed": 503,
    },
    {
        "id": "var-jpeg-90-12b",
        "desc": "12-byte payload + JPEG quality 90",
        "payload_bytes": 12,
        "psnr_min": 41.0,
        "attacks": [{"kind": "jpeg", "quality": 90, "ber": 0.02}],
        "images": ["lenna"],
        "seed": 504,
    },
    {
        "id": "var-jpeg-70-16b",
        "desc": "16-byte payload + JPEG quality 70",
        "payload_bytes": 16,
        "psnr_min": 37.0,
        "attacks": [{"kind": "jpeg", "quality": 70, "ber": 0.05}],
        "images": ["lenna"],
        "seed": 505,
    },
    {
        "id": "var-noise-1",
        "desc": "16-byte payload + Gaussian noise sigma 1.0",
        "payload_bytes": 16,
        "psnr_min": 40.0,
        "attacks": [{"kind": "gauss", "sigma": 1.0, "ber": 0.02}],
        "images": ["lenna"],
        "seed": 506,
    },
    {
        "id": "var-noise-3",
        "desc": "16-byte payload + Gaussian noise sigma 3.0",
        "payload_bytes": 16,
        "psnr_min": 37.0,
        "attacks": [{"kind": "gauss", "sigma": 3.0, "ber": 0.05}],
        "images": ["lenna"],
        "seed": 507,
    },
    {
        "id": "var-combo",
        "desc": "16-byte payload + JPEG 75 and noise sigma 1.5",
        "payload_bytes": 16,
        "psnr_min": 38.0,
        "attacks": [
            {"kind": "jpeg", "quality": 75, "ber": 0.05},
            {"kind": "gauss", "sigma": 1.5, "ber": 0.05},
        ],
        "images": ["lenna"],
        "seed": 508,
    },
    {
        "id": "var-synth-12b",
        "desc": "12-byte payload on unseen synthetic images",
        "payload_bytes": 12,
        "psnr_min": 39.0,
        "attacks": [],
        "images": ["synth-a", "synth-b", "synth-c"],
        "seed": 509,
    },
    {
        "id": "var-keyed-24b",
        "desc": "24-byte payload with distinct keys on the same image",
        "payload_bytes": 24,
        "psnr_min": 38.5,
        "attacks": [],
        "images": ["lenna"],
        "special": "keyed",
        "seed": 510,
    },
    {
        "id": "var-synth-a-jpeg85",
        "desc": "16-byte payload on synthetic 128x128 + JPEG 85",
        "payload_bytes": 16,
        "psnr_min": 38.0,
        "attacks": [{"kind": "jpeg", "quality": 85, "ber": 0.05}],
        "images": ["synth-a"],
        "seed": 511,
    },
    {
        "id": "var-40b-clean",
        "desc": "40-byte payload, clean, PSNR >= 38",
        "payload_bytes": 40,
        "psnr_min": 38.0,
        "attacks": [],
        "images": ["lenna"],
        "seed": 512,
    },
    {
        "id": "var-synth-b-8b",
        "desc": "8-byte payload on synthetic 96x96",
        "payload_bytes": 8,
        "psnr_min": 39.0,
        "attacks": [],
        "images": ["synth-b"],
        "seed": 513,
    },
]


CLI_PROMPT = """You are implementing an invisible image watermarking program in Python.

Write a complete, self-contained file `watermark.py` with a command line interface:

  python watermark.py embed --input IN --output OUT --message "TEXT" [--key INT]
  python watermark.py extract --input IN [--key INT]

Rules:
- `embed` reads the image file at IN (PNG; RGB, RGBA or grayscale), embeds the message as an invisible 8x8 block-DCT watermark, and writes a valid image file to OUT. OUT ends with .png: write a PNG with the same width and height as the input. Never modify IN.
- Invisibility: PSNR(input, output) >= {psnr:.1f} dB computed on the decoded RGB pixels.
- `extract` reads the watermarked image file at IN and prints the exact original message to stdout and nothing else on stdout (a trailing newline is fine). It must recover the message from the image file and the key alone.
- `--key` is an integer, default 0. embed and extract must use the same key.
- Messages are UTF-8 text, byte length 1 up to the image capacity; the program must support at least 12 bytes on a 96x96 image and at least 25 bytes on a 128x160 image (capacity must scale with image size; store the message length inside the watermark).
- embed and extract run in separate processes using only the image files.
- numpy, scipy and Pillow are allowed. Do NOT import cv2/OpenCV, skimage, imageio, matplotlib or torch (the grader blocks them).
- Exit status 0 on success; print errors to stderr and exit non-zero.

Respond with a single ```python code block containing the complete `watermark.py`, nothing else."""


def build_cli_prompt(task):
    return CLI_PROMPT.format(psnr=task["psnr_min"])


CLI_TASKS = [
    {
        "id": "cli-lenna-hello",
        "kind": "cli",
        "desc": "CLI: embed/extract 'Hello, World' on lenna via PNG files, PSNR >= 38",
        "message": "Hello, World",
        "key": 7,
        "psnr_min": 38.0,
        "images": ["lenna"],
        "seed": 701,
    },
    {
        "id": "cli-synth-b-96-hello",
        "kind": "cli",
        "desc": "CLI: 12-byte message on 96x96 synthetic image, PSNR >= 37",
        "message": "Hello, World",
        "key": 42,
        "psnr_min": 37.0,
        "images": ["synth-b"],
        "seed": 702,
    },
    {
        "id": "cli-synth-a-128",
        "kind": "cli",
        "desc": "CLI: 14-byte message on 128x128 synthetic image, PSNR >= 38",
        "message": "watermark-1234",
        "key": 3,
        "psnr_min": 38.0,
        "images": ["synth-a"],
        "seed": 703,
    },
    {
        "id": "cli-synth-c-160",
        "kind": "cli",
        "desc": "CLI: 25-byte message on 128x160 synthetic image, PSNR >= 37",
        "message": "custom message length 24!!",
        "key": 99,
        "psnr_min": 37.0,
        "images": ["synth-c"],
        "seed": 704,
    },
    {
        "id": "cli-lenna-keyed",
        "kind": "cli",
        "desc": "CLI: 'Project Alpha' on lenna with key 12345, PSNR >= 39",
        "message": "Project Alpha",
        "key": 12345,
        "psnr_min": 39.0,
        "images": ["lenna"],
        "seed": 705,
    },
    {
        "id": "cli-lenna-hi",
        "kind": "cli",
        "desc": "CLI: short 'Hi' message on lenna, PSNR >= 39",
        "message": "Hi",
        "key": 0,
        "psnr_min": 39.0,
        "images": ["lenna"],
        "seed": 706,
    },
]


EXTENDED_TASKS = [
    {
        "id": "ext-cli-long-message",
        "kind": "cli",
        "desc": "CLI extended: 92-byte message on lenna (capacity scaling), PSNR >= 38",
        "message": 'Extended CLI test: a much longer message that must survive block capacity limits 0123456789!',
        "key": 2026,
        "psnr_min": 38.0,
        "images": ["lenna"],
        "seed": 801,
    },
]

SUITES = {"base": TASKS, "variants": VARIANTS, "cli": CLI_TASKS, "extended": EXTENDED_TASKS}

SUITE_INFO = {
    "base": {
        "name": "base",
        "scope": "function API, in-memory numpy arrays: embed(img, payload, key) / extract(img, key)",
        "introduced": "iter1/iter2",
        "detail": "8x8 block-DCT QIM watermark on RGB uint8 arrays; clean, PSNR, JPEG 60/80, noise, 32-byte capacity, synthetic images, keyed tasks.",
    },
    "variants": {
        "name": "variants",
        "scope": "function API, in-memory numpy arrays (unseen payloads/attacks)",
        "introduced": "iter2",
        "detail": "Held-out generalization suite: payload 8-40 bytes, PSNR 37-41, JPEG 70-90, noise 1-3, combined attack, synthetic images, keyed.",
    },
    "extended": {
        "name": "extended",
        "scope": "CLI program with file I/O (extended unseen cases): longer UTF-8 messages requiring capacity scaling",
        "introduced": "iter3",
        "detail": "Single extended CLI task: 80-byte message on lenna, separate embed/extract subprocesses, PNG output validity, PSNR >= 38, exact stdout.",
    },
    "cli": {
        "name": "cli",
        "scope": "CLI program with file I/O: numpy/scipy/Pillow allowed (cv2 blocked); PNG input -> valid image output; --input/--output/--message/--key; variable-length UTF-8 messages",
        "introduced": "iter3",
        "detail": "Runs embed/extract as separate subprocesses; checks exit 0, input untouched, valid PNG output, shape, PSNR, exact stdout message; messages 2-25 bytes on 96x96..128x160/lenna.",
    },
}

