# Auto-QChem+ -- containerized app (HF Spaces Docker SDK / AWS ECS-Fargate).
# Runs the self-contained OFFLINE demo (no SSH/cluster) so a public Space works
# out of the box: web UI + Mol* + descriptors + analytics on bundled sample data.
FROM python:3.11-slim

# Non-root user: HF Spaces runs the container as uid 1000 with a read-only /app,
# so the app must not write to its source tree. We give it a writable /data and
# point the default SQLite store there (AQP_DATA_DIR) -- otherwise persist-by-
# default would crash on boot trying to create aqp_demo.db in a read-only CWD.
RUN useradd --create-home --uid 1000 appuser && mkdir -p /data

# libx*/libexpat: RDKit's 2D drawer (rdkit.Chem.Draw.rdMolDraw2D) dynamically links
#   them at import -- absent from python:3.11-slim, every molecule SVG would be a
#   "structure unavailable" placeholder without them.
# openssh-client: per-user HPC (SSHRemote) shells out to ssh/scp to submit cluster
#   jobs -- not shipped by slim, so real compute needs it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libxrender1 libxext6 libexpat1 openssh-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

# analytics (umap-learn) is included so the public demo has UMAP clustering, not
# just the sklearn fallback; db/export for persistence + .xlsx download.
RUN pip install --no-cache-dir ".[web,geom,analytics,db,export]" \
    && chown -R appuser:appuser /app /data

USER appuser
ENV AQP_DEMO_OFFLINE=1 \
    AQP_DATA_DIR=/data \
    HOME=/home/appuser \
    PYTHONUNBUFFERED=1

# HF Spaces expects the app on 7860
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/health').status==200 else 1)"
CMD ["uvicorn", "autoqchem_plus.api.demo:app", "--host", "0.0.0.0", "--port", "7860"]
