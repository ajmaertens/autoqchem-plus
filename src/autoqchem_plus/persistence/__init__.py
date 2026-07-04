"""Durable persistence for Auto-QChem+ (SQLite/Postgres + content-addressed blobs).

    from autoqchem_plus.persistence import SqlStore, FilesystemBlobStore
    store = SqlStore("postgresql+psycopg://user@host/autoqchem")   # or sqlite:///aqp.db
    blobs = FilesystemBlobStore("blobs/")                          # or S3BlobStore(bucket)

Requires the 'db' extra: pip install "autoqchem-plus[db]".
"""
from .blobs import FilesystemBlobStore, S3BlobStore, sha256_hex
from .legacy_mongo import LegacyMongoImporter
from .store import SqlStore, method_hash

__all__ = ["SqlStore", "method_hash", "FilesystemBlobStore", "S3BlobStore", "sha256_hex",
           "LegacyMongoImporter"]
