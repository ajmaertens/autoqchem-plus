"""Per-user HPC compute: credential encryption + SSH keypair generation.

Backs the ``ComputeProfile`` (docs/modernization/per-user-hpc.md): a user's cluster
private key is stored **Fernet-encrypted at rest** and only ever decrypted to a
short-lived ``0600`` identity file for a live SSH call. Requires ``cryptography``
(the ``web`` extra). The symmetric key comes from ``AQP_SECRET_KEY`` -- set it in
any real deployment; a stable dev fallback is derived so tests/offline work.
"""
from __future__ import annotations

import base64
import hashlib
import os


# Cluster presets: pre-fill the cluster-specific bits so a user only supplies their
# username (+ installs the shown public key). `engines` is informational for the UI.
PRESETS = {
    # Hoffman2 moved from Grid Engine to Slurm in 2026, on a new login host. The
    # old host is the "legacy" Grid Engine partition: OARC asks that no new qsub
    # jobs go there without a granted exception. $HOME and $SCRATCH are shared, so
    # an authorized_keys entry and the scratch path carry over between the two.
    "hoffman2": {
        "name": "hoffman2", "label": "Hoffman2 (UCLA)", "scheduler": "slurm",
        "host": "hoffman2.oarc.ucla.edu",
        "module_init": "/u/local/Modules/default/init/modules.sh",
        # Slurm Hoffman2 provides Gaussian as a module, but no longer ORCA, xtb or
        # CREST: install those yourself and give their location (engine_paths).
        # ORCA 6.1 is built against OpenMPI 4.1.8, which IS a module.
        "module_map": {"gaussian": "gaussian/g16c02_avx", "orca": "openmpi/4.1.8"},
        # OARC's ORCA 6.1.1 build is still installed, just not offered as a module.
        "engine_paths": {"orca": "/u/local/apps/orca/6.1.1/shared_openmpi418"},
        "scratch_hint": "/u/scratch/<u>/<user>/aqp",
        "engines": ["xtb", "orca", "gaussian", "crest"],
        "notes": "Enter your Hoffman2 username, then add the generated public key to "
                 "~/.ssh/authorized_keys on Hoffman2. If you belong to more than one "
                 "Slurm account, set it under advanced options (account); use "
                 "QOS highp only to run on your group's own nodes. Do not set a "
                 "partition: Hoffman2 picks it from the account. ORCA, xtb and "
                 "CREST are no longer cluster modules: install them in your home "
                 "or project directory and give their locations.",
    },
    "hoffman2_legacy": {
        "name": "hoffman2_legacy", "label": "Hoffman2 legacy Grid Engine (UCLA)",
        "scheduler": "sge", "host": "hoffman2.idre.ucla.edu",
        "module_init": "/u/local/Modules/default/init/modules.sh",
        "scratch_hint": "/u/scratch/<u>/<user>/aqp",
        "engines": ["xtb", "orca", "gaussian", "crest"],
        "notes": "Only if your group has an exception to keep using Grid Engine "
                 "(qsub). Everyone else: use the Hoffman2 (Slurm) preset.",
    },
    "generic_sge": {
        "name": "generic_sge", "label": "Other SGE/UGE cluster", "scheduler": "sge",
        "host": "", "module_init": None, "scratch_hint": "/scratch/<user>/aqp",
        "engines": ["xtb", "orca", "gaussian", "crest"],
        "notes": "Point at any SGE cluster with the engine modules/binaries you need.",
    },
    "generic_slurm": {
        "name": "generic_slurm", "label": "SLURM cluster", "scheduler": "slurm",
        "host": "", "module_init": None, "scratch_hint": "/scratch/<user>/aqp",
        "engines": ["xtb", "orca", "gaussian", "crest"],
        "notes": "Point at any SLURM cluster; set the account, partition or QOS your "
                 "cluster needs in advanced options.",
    },
}


def _fernet():
    from cryptography.fernet import Fernet

    secret = os.environ.get("AQP_SECRET_KEY", "aqp-dev-insecure-secret")
    try:
        return Fernet(secret)                      # already a valid 32-byte urlsafe key
    except Exception:
        key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())
        return Fernet(key)                         # derive a stable key from any string


def encrypt(plaintext: str) -> str:
    return _fernet().encrypt(plaintext.encode()).decode()


def decrypt(token: str) -> str:
    return _fernet().decrypt(token.encode()).decode()


def generate_ssh_keypair() -> "tuple[str, str]":
    """A fresh Ed25519 keypair in OpenSSH format -> (private_openssh, public_openssh).
    The public key is what the user installs in their cluster's authorized_keys."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    priv = ed25519.Ed25519PrivateKey.generate()
    private = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.OpenSSH,
        encryption_algorithm=serialization.NoEncryption()).decode()
    public = priv.public_key().public_bytes(
        encoding=serialization.Encoding.OpenSSH,
        format=serialization.PublicFormat.OpenSSH).decode()
    return private, public


def public_from_private(private_openssh: str) -> "str | None":
    """Derive the OpenSSH public key from an uploaded private key (best-effort)."""
    try:
        from cryptography.hazmat.primitives import serialization
        key = serialization.load_ssh_private_key(private_openssh.encode(), password=None)
        return key.public_key().public_bytes(
            encoding=serialization.Encoding.OpenSSH,
            format=serialization.PublicFormat.OpenSSH).decode()
    except Exception:
        return None
