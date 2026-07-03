"""Content-addressed blob storage (roadmap §2: raw logs/geometries in S3).

Blobs are keyed by their SHA-256, so identical content is stored once (automatic
dedup) and references are immutable. ``FilesystemBlobStore`` is the local/dev
backend; ``S3BlobStore`` (boto3, optional ``db`` extra) is the production backend
with the same interface.
"""
from __future__ import annotations

import hashlib
import os
from typing import Optional, Protocol


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BlobStore(Protocol):
    def put(self, data: bytes) -> str: ...        # -> content hash
    def get(self, key: str) -> Optional[bytes]: ...
    def exists(self, key: str) -> bool: ...


class FilesystemBlobStore:
    """Store blobs under ``root`` sharded by hash prefix (root/ab/abcdef...)."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _path(self, key: str) -> str:
        return os.path.join(self.root, key[:2], key)

    def put(self, data: bytes) -> str:
        if isinstance(data, str):
            data = data.encode()
        key = sha256_hex(data)
        path = self._path(key)
        if not os.path.isfile(path):            # content-addressed -> write once
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
        return key

    def get(self, key: str) -> Optional[bytes]:
        try:
            with open(self._path(key), "rb") as f:
                return f.read()
        except OSError:
            return None

    def exists(self, key: str) -> bool:
        return os.path.isfile(self._path(key))


class S3BlobStore:
    """Content-addressed blobs in an S3 bucket (keys = ``prefix/<sha256>``)."""

    def __init__(self, bucket: str, prefix: str = "blobs", client=None):
        import boto3  # optional 'db' extra

        self.bucket = bucket
        self.prefix = prefix.rstrip("/")
        self.s3 = client or boto3.client("s3")

    def _key(self, h: str) -> str:
        return f"{self.prefix}/{h}"

    def put(self, data: bytes) -> str:
        if isinstance(data, str):
            data = data.encode()
        h = sha256_hex(data)
        if not self.exists(h):
            self.s3.put_object(Bucket=self.bucket, Key=self._key(h), Body=data)
        return h

    def get(self, key: str) -> Optional[bytes]:
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read()
        except Exception:
            return None

    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._key(key))
            return True
        except Exception:
            return False
