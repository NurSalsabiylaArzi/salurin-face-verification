from pathlib import Path
from io import BytesIO
import hashlib
import json
import threading
import time
import warnings

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent

THRESHOLD = 0.426583500
ENROLLMENT_COUNT = 5

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
MAX_IMAGE_SIDE = 6000

MODEL_SHA256 = (
    "4c06341c33c2ca1f86781dab0e829f88a"
    "d5b64be9fba56e56bc9ebdefc619e43"
)

DETECTOR_SHA256 = (
    "8f2383e4dd3cfbb4553ea8718107fc042"
    "3210dc964f9f4280604804ed2552fa4"
)

DESTINATION = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


class FaceInputError(ValueError):
    def __init__(self, code, message, sample_index=None):
        super().__init__(message)
        self.code = code
        self.sample_index = sample_index


def unit_embedding(value):
    vector = np.asarray(value, dtype=np.float32).reshape(-1)

    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError("Embedding harus berisi 512 angka yang valid")

    length = float(np.linalg.norm(vector))

    if not np.isfinite(length) or length <= 1e-10:
        raise ValueError("Panjang embedding tidak valid")

    return vector / length


def matriks_similarity(points):
    points = np.asarray(points, dtype=np.float64)

    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise FaceInputError(
            "invalid_landmarks",
            "Titik wajah tidak valid",
        )

    rows = []
    for x, y in points:
        rows.extend(([x, -y, 1, 0], [y, x, 0, 1]))

    params, _, rank, _ = np.linalg.lstsq(
        np.asarray(rows),
        DESTINATION.astype(np.float64).reshape(-1),
        rcond=None,
    )

    if rank != 4 or not np.isfinite(params).all():
        raise FaceInputError(
            "alignment_failed",
            "Penyelarasan wajah gagal",
        )

    a, b, tx, ty = params

    if np.hypot(a, b) <= 1e-10:
        raise FaceInputError(
            "alignment_failed",
            "Skala wajah tidak valid",
        )

    return np.array([
        [a, -b, tx],
        [b, a, ty],
    ])


def baca_gambar(data):
    if not isinstance(data, bytes) or not data:
        raise FaceInputError(
            "invalid_image",
            "Isi foto tidak valid",
        )

    if len(data) > MAX_IMAGE_BYTES:
        raise FaceInputError(
            "image_too_large",
            "Ukuran foto maksimal 5 MiB",
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning,
            )

            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise FaceInputError(
                        "unsupported_format",
                        "Gunakan foto JPEG atau PNG",
                    )

                if getattr(image, "n_frames", 1) != 1:
                    raise FaceInputError(
                        "animated_image",
                        "Gunakan satu foto, bukan animasi",
                    )

                width, height = image.size

                if (
                    width * height > MAX_IMAGE_PIXELS
                    or max(width, height) > MAX_IMAGE_SIDE
                ):
                    raise FaceInputError(
                        "image_dimensions",
                        "Foto maksimal 12 megapiksel "
                        "dan sisi 6000 piksel",
                    )

                image.load()

                with ImageOps.exif_transpose(image) as upright:
                    rgb = np.array(
                        upright.convert("RGB"),
                        dtype=np.uint8,
                    )

        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    except FaceInputError:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise FaceInputError(
            "invalid_image",
            "Foto rusak atau tidak dapat dibaca",
        ) from error


class ArcFaceEngine:
    def __init__(self, root=ROOT):
        root = Path(root).resolve()

        model_path = (
            root / "models/arcface_resnet50/w600k_r50.onnx"
        )
        detector_path = (
            root / "models/face_detection_yunet_2023mar.onnx"
        )

        for path, expected in (
            (model_path, MODEL_SHA256),
            (detector_path, DETECTOR_SHA256),
        ):
            with path.open("rb") as file:
                actual = hashlib.file_digest(
                    file, "sha256"
                ).hexdigest()

            if actual != expected:
                raise ValueError(
                    f"Hash model tidak sesuai: {path.name}"
                )

        self._lock = threading.RLock()

        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path),
            "",
            (320, 320),
            0.9,
        )

        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()

        if (
            len(inputs) != 1
            or len(outputs) != 1
            or inputs[0].type != "tensor(float)"
            or tuple(inputs[0].shape[-3:]) != (3, 112, 112)
            or outputs[0].shape[-1] != 512
        ):
            raise ValueError(
                "Struktur model ArcFace tidak sesuai"
            )

        self._input_name = inputs[0].name
        self._output_name = outputs[0].name

        signature = {
            "model_sha256": MODEL_SHA256,
            "detector_sha256": DETECTOR_SHA256,
            "detector_score_threshold": 0.9,
            "preprocessing": "similarity5-112-RGB-127.5-v1",
            "aggregation": "mean5-unit-then-L2-v1",
        }

        payload = json.dumps(
            signature, sort_keys=True
        ).encode("utf-8")

        self.embedding_version = hashlib.sha256(
            payload
        ).hexdigest()

        decision = (
            f"{self.embedding_version}:{THRESHOLD:.9f}"
        )

        self.decision_version = hashlib.sha256(
            decision.encode("utf-8")
        ).hexdigest()

    def info(self):
        return {
            "model": "ArcFace_w600k_r50",
            "threshold": THRESHOLD,
            "enrollment_count": ENROLLMENT_COUNT,
            "embedding_version": self.embedding_version,
            "decision_version": self.decision_version,
            "providers": self._session.get_providers(),
        }

    def _feature(self, aligned):
        blob = cv2.dnn.blobFromImage(
            aligned,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
            crop=False,
        )

        result = self._session.run(
            [self._output_name],
            {self._input_name: blob},
        )[0]

        if result.shape != (1, 512):
            raise ValueError(
                "Ukuran hasil ArcFace tidak sesuai"
            )

        return unit_embedding(result)

    def encode(self, image_bytes):
        start = time.perf_counter()

        image = baca_gambar(image_bytes)
        height, width = image.shape[:2]

        with self._lock:
            self._detector.setInputSize((width, height))
            _, faces = self._detector.detect(image)

            count = 0 if faces is None else len(faces)

            if count != 1:
                raise FaceInputError(
                    "no_face" if count == 0 else "multiple_faces",
                    "Wajah tidak ditemukan"
                    if count == 0
                    else "Pastikan hanya satu orang di dalam foto",
                )

            face = faces[0]

            if (
                face.shape != (15,)
                or not np.isfinite(face).all()
            ):
                raise FaceInputError(
                    "invalid_face",
                    "Deteksi wajah tidak valid",
                )

            x, y, w, h = map(float, face[:4])

            if (
                w <= 0
                or h <= 0
                or x < 0
                or y < 0
                or x + w > width
                or y + h > height
            ):
                raise FaceInputError(
                    "face_outside_image",
                    "Pastikan seluruh wajah terlihat",
                )

            matrix = matriks_similarity(
                face[4:14].reshape(5, 2)
            )

            aligned = cv2.warpAffine(
                image,
                matrix,
                (112, 112),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            vector = self._feature(aligned)

        gray = cv2.cvtColor(
            aligned, cv2.COLOR_BGR2GRAY
        )

        quality = {
            "detector_score": float(face[14]),
            "face_width_ratio": w / width,
            "brightness": float(gray.mean()),
            "sharpness": float(
                cv2.Laplacian(gray, cv2.CV_64F).var()
            ),
            "processing_ms": (
                time.perf_counter() - start
            ) * 1000,
        }

        return vector, quality

    def make_reference(self, images):
        if len(images) != ENROLLMENT_COUNT:
            raise FaceInputError(
                "enrollment_count",
                "Pendaftaran memerlukan 5 foto satu orang",
            )

        seen = set()
        vectors = []
        qualities = []

        for index, data in enumerate(images, 1):
            try:
                if not isinstance(data, bytes):
                    raise FaceInputError(
                        "invalid_image",
                        "Isi foto tidak valid",
                    )

                digest = hashlib.sha256(data).hexdigest()

                if digest in seen:
                    raise FaceInputError(
                        "duplicate_photo",
                        "Ada file foto yang sama persis",
                    )

                vector, quality = self.encode(data)

            except FaceInputError as error:
                raise FaceInputError(
                    error.code,
                    str(error),
                    sample_index=index,
                ) from error

            seen.add(digest)
            vectors.append(vector)
            qualities.append(quality)

        return {
            "embedding": unit_embedding(
                np.mean(np.stack(vectors), axis=0)
            ),
            "embedding_version": self.embedding_version,
            "sample_count": ENROLLMENT_COUNT,
            "quality": qualities,
        }

    def verify(self, image_bytes, reference):
        if (
            reference["embedding_version"]
            != self.embedding_version
        ):
            raise ValueError(
                "Versi referensi berbeda; perlu pendaftaran ulang"
            )

        saved = unit_embedding(reference["embedding"])
        probe, quality = self.encode(image_bytes)

        # Cosine merupakan skor kemiripan, bukan persentase keyakinan.
        cosine = float(
            np.clip(np.dot(probe, saved), -1, 1)
        )

        return {
            "matched": cosine >= THRESHOLD,
            "cosine": cosine,
            "threshold": THRESHOLD,
            "embedding_version": self.embedding_version,
            "decision_version": self.decision_version,
            "quality": quality,
        }

    def self_check(self):
        matrix = matriks_similarity(DESTINATION)

        if not np.allclose(
            matrix,
            [[1, 0, 0], [0, 1, 0]],
            atol=1e-5,
        ):
            raise ValueError(
                "Pemeriksaan alignment gagal"
            )

        with self._lock:
            vector = self._feature(
                np.zeros((112, 112, 3), dtype=np.uint8)
            )

        if not np.isclose(
            np.linalg.norm(vector), 1.0, atol=1e-5
        ):
            raise ValueError(
                "Normalisasi embedding gagal"
            )

        return vector.shape


def main():
    print("Memuat ArcFace dan YuNet; memeriksa hash...")

    engine = ArcFaceEngine()
    shape = engine.self_check()

    print("Hash model dan alignment: lulus")
    print("Ukuran embedding sintetis:", shape)
    print("Provider:", engine.info()["providers"])
    print(f"Threshold: {THRESHOLD:.9f}")
    print("MESIN ARCFACE SALURIN SIAP")
    print(
        "Uji sintetis selesai; kamera dan foto "
        "penelitian tidak dibuka."
    )


if __name__ == "__main__":
    main()