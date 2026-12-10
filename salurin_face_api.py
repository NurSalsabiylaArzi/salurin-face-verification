
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import argparse
import os
import re
import secrets
import sqlite3
import threading

import numpy as np
from fastapi import (
    Depends, FastAPI, File, HTTPException, Request, UploadFile,
)
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.concurrency import run_in_threadpool

from salurin_inferensi import (
    ArcFaceEngine, ENROLLMENT_COUNT, FaceInputError,
    MAX_IMAGE_BYTES, unit_embedding,
)

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "runtime_salurin/referensi.sqlite3"
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


def gagal(status, code, message):
    raise HTTPException(
        status_code=status,
        detail={"code": code, "message": message},
    )


def periksa_id(person_id):
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", person_id
    ):
        gagal(
            422, "invalid_person_id",
            "ID maksimal 64 karakter: huruf, angka, tanda - atau _",
        )


class AlreadyEnrolledError(Exception):
    pass


class ReferenceStore:
    def __init__(self, path):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(
            str(path), timeout=10, check_same_thread=False
        )
        with self._db:
            self._db.execute("""
                CREATE TABLE IF NOT EXISTS face_references (
                    person_id TEXT PRIMARY KEY,
                    embedding BLOB NOT NULL,
                    embedding_version TEXT NOT NULL,
                    sample_count INTEGER NOT NULL
                        CHECK(sample_count = 5),
                    created_at TEXT NOT NULL
                )
            """)

    def get(self, person_id):
        with self._lock:
            row = self._db.execute(
                "SELECT embedding, embedding_version, sample_count, "
                "created_at FROM face_references WHERE person_id = ?",
                (person_id,),
            ).fetchone()

        if row is None:
            return None

        if len(row[0]) != 512 * 4:
            raise ValueError(
                "Ukuran referensi tersimpan tidak valid"
            )

        return {
            "embedding": unit_embedding(
                np.frombuffer(row[0], dtype="<f4").copy()
            ),
            "embedding_version": row[1],
            "sample_count": row[2],
            "created_at": row[3],
        }

    def add(self, person_id, reference):
        vector = unit_embedding(reference["embedding"])
        payload = vector.astype("<f4", copy=False).tobytes()

        created_at = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )

        with self._lock:
            try:
                with self._db:
                    self._db.execute(
                        "INSERT INTO face_references "
                        "(person_id, embedding, embedding_version, "
                        "sample_count, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            person_id,
                            payload,
                            reference["embedding_version"],
                            reference["sample_count"],
                            created_at,
                        ),
                    )
            except sqlite3.IntegrityError as error:
                exists = self._db.execute(
                    "SELECT 1 FROM face_references "
                    "WHERE person_id = ?",
                    (person_id,),
                ).fetchone()

                if exists:
                    raise AlreadyEnrolledError(
                        person_id
                    ) from error
                raise

        return created_at

    def close(self):
        with self._lock:
            self._db.close()


async def wajib_kunci(
    request: Request,
    supplied: str | None = Depends(API_KEY_HEADER),
):
    expected = request.app.state.api_key

    if not supplied or not secrets.compare_digest(
        supplied.encode("utf-8"),
        expected.encode("utf-8"),
    ):
        gagal(
            401, "unauthorized",
            "Kunci akses tidak sesuai",
        )


async def baca_upload(upload):
    data = await upload.read(MAX_IMAGE_BYTES + 1)

    if len(data) > MAX_IMAGE_BYTES:
        gagal(
            413, "image_too_large",
            "Ukuran satu foto maksimal 5 MiB",
        )

    if not data:
        gagal(
            422, "invalid_image",
            "File foto kosong",
        )

    return data


def create_app(
    database_path=DB_PATH,
    engine_factory=ArcFaceEngine,
    api_key=None,
):
    @asynccontextmanager
    async def lifespan(application):
        key = (
            api_key if api_key is not None
            else os.environ.get("SALURIN_API_KEY", "")
        )

        if not re.fullmatch(
            r"[A-Za-z0-9_-]{32,128}", key
        ):
            raise RuntimeError(
                "Isi SALURIN_API_KEY dengan kunci acak "
                "32-128 karakter"
            )

        engine = await run_in_threadpool(engine_factory)
        await run_in_threadpool(engine.self_check)

        if str(database_path) != ":memory:":
            Path(database_path).parent.mkdir(
                parents=True, exist_ok=True
            )

        store = ReferenceStore(database_path)

        application.state.engine = engine
        application.state.store = store
        application.state.api_key = key

        try:
            yield
        finally:
            store.close()

    application = FastAPI(
        title="Salurin Face API",
        telemetry={
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
            "auto_configure": False,
        },
        version="0.1.0",
        description=(
            "Layanan demo penelitian: pendaftaran "
            "dan verifikasi 1:1. ID orang mengikuti "
            "ID pada aplikasi Salurin."
        ),
        lifespan=lifespan,
    )

    @application.exception_handler(FaceInputError)
    async def face_input_error(request, error):
        detail = {
            "code": error.code,
            "message": str(error),
        }

        if error.sample_index is not None:
            detail["sample_index"] = error.sample_index

        status = (
            413 if error.code == "image_too_large"
            else 422
        )

        return JSONResponse(
            status_code=status,
            content={"detail": detail},
        )

    @application.get("/health")
    def health():
        return {
            "status": "ok",
            "service": "Salurin Face API",
        }

    @application.get(
        "/v1/model",
        dependencies=[Depends(wajib_kunci)],
    )
    def model_info(request: Request):
        return request.app.state.engine.info()

    @application.get(
        "/v1/people/{person_id}",
        dependencies=[Depends(wajib_kunci)],
    )
    def enrollment_status(person_id: str, request: Request):
        periksa_id(person_id)

        reference = request.app.state.store.get(person_id)

        if reference is None:
            gagal(
                404, "not_enrolled",
                "ID ini belum didaftarkan",
            )

        return {
            "person_id": person_id,
            "enrolled": True,
            "sample_count": reference["sample_count"],
            "embedding_version": reference["embedding_version"],
            "created_at": reference["created_at"],
        }

    @application.post(
        "/v1/people/{person_id}/enroll",
        status_code=201,
        dependencies=[Depends(wajib_kunci)],
    )
    async def enroll(
        person_id: str,
        request: Request,
        photos: list[UploadFile] = File(...),
    ):
        try:
            periksa_id(person_id)
            store = request.app.state.store

            existing = await run_in_threadpool(
                store.get, person_id
            )

            if existing is not None:
                gagal(
                    409, "already_enrolled",
                    "ID sudah terdaftar; referensi tidak ditimpa",
                )

            if len(photos) != ENROLLMENT_COUNT:
                gagal(
                    422, "enrollment_count",
                    "Kirim tepat 5 foto satu orang "
                    "melalui kolom photos",
                )

            images = [
                await baca_upload(photo)
                for photo in photos
            ]

            reference = await run_in_threadpool(
                request.app.state.engine.make_reference,
                images,
            )

            try:
                created_at = await run_in_threadpool(
                    store.add, person_id, reference
                )
            except AlreadyEnrolledError:
                gagal(
                    409, "already_enrolled",
                    "ID sudah terdaftar; referensi tidak ditimpa",
                )

            return {
                "person_id": person_id,
                "enrolled": True,
                "sample_count": reference["sample_count"],
                "embedding_version": reference["embedding_version"],
                "created_at": created_at,
            }

        finally:
            for photo in photos:
                await photo.close()

    @application.post(
        "/v1/people/{person_id}/verify",
        dependencies=[Depends(wajib_kunci)],
    )
    async def verify(
        person_id: str,
        request: Request,
        photo: UploadFile = File(...),
    ):
        try:
            periksa_id(person_id)

            reference = await run_in_threadpool(
                request.app.state.store.get,
                person_id,
            )

            if reference is None:
                gagal(
                    404, "not_enrolled",
                    "ID ini belum didaftarkan",
                )

            engine = request.app.state.engine

            if (
                reference["embedding_version"]
                != engine.embedding_version
            ):
                gagal(
                    409, "reference_version_mismatch",
                    "Versi referensi berbeda dari model aktif",
                )

            data = await baca_upload(photo)

            result = await run_in_threadpool(
                engine.verify, data, reference
            )

            return {
                "person_id": person_id,
                **result,
            }

        finally:
            await photo.close()

    return application


app = create_app()


def pemeriksaan_awal():
    from io import BytesIO
    from PIL import Image
    from fastapi.testclient import TestClient

    key = secrets.token_urlsafe(32)
    headers = {"X-API-Key": key}

    image = BytesIO()
    Image.new(
        "RGB", (320, 320), "black"
    ).save(image, "PNG")

    trial_app = create_app(
        database_path=":memory:",
        api_key=key,
    )

    with TestClient(trial_app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/model").status_code == 401

        response = client.get(
            "/v1/model", headers=headers
        )
        assert response.status_code == 200
        assert (
            response.json()["model"]
            == "ArcFace_w600k_r50"
        )
        assert (
            response.json()["enrollment_count"]
            == 5
        )

        response = client.get(
            "/v1/people/uji-sintetis",
            headers=headers,
        )
        assert response.status_code == 404

        response = client.post(
            "/v1/people/uji-sintetis/enroll",
            headers=headers,
            files=[
                (
                    "photos",
                    (
                        "uji.png",
                        image.getvalue(),
                        "image/png",
                    ),
                )
            ],
        )

        assert response.status_code == 422
        assert (
            response.json()["detail"]["code"]
            == "enrollment_count"
        )

        engine = trial_app.state.engine

        try:
            engine.encode(image.getvalue())
        except FaceInputError as error:
            assert error.code == "no_face"
        else:
            raise AssertionError(
                "Gambar kosong seharusnya tidak berwajah"
            )

    print("Model ArcFace dan koneksi internal API: lulus")
    print("Kunci akses, ID, jumlah foto: lulus")
    print("Gambar sintetis tanpa wajah: ditolak sesuai harapan")
    print("PEMERIKSAAN AWAL API LULUS")
    print("Database uji hanya di RAM; kamera tidak dibuka.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.check:
        pemeriksaan_awal()
        return

    import uvicorn

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
