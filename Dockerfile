# Auto-QChem+ -- containerized app (HF Spaces Docker SDK / AWS ECS-Fargate).
# Runs the self-contained OFFLINE demo (no SSH/cluster) so a public Space works
# out of the box: web UI + Mol* + descriptors + analytics on bundled sample data.
FROM python:3.11-slim

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir ".[web,geom,db,export]"

# self-contained demo (LocalExecutor + bundled sample outputs; no cluster)
ENV AQP_DEMO_OFFLINE=1

# HF Spaces expects the app on 7860
EXPOSE 7860
CMD ["uvicorn", "autoqchem_plus.api.demo:app", "--host", "0.0.0.0", "--port", "7860"]
