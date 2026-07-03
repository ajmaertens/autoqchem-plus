# Deploying Auto-QChem+

## HuggingFace Spaces (open demo)
1. Create a new **Space** → SDK: **Docker**.
2. Put the repo `Dockerfile` at the Space root (or add this repo as the Space
   source). Use the front-matter in `deploy/huggingface-space/README.md`.
3. The Space runs the offline demo (`AQP_DEMO_OFFLINE=1`) on port 7860 —
   self-contained (no SSH/cluster), so it works out of the box.

## Container (AWS ECS/Fargate or anywhere)
```bash
docker build -t autoqchem-plus .
docker run -p 7860:7860 autoqchem-plus            # offline demo
# full app (real compute) -- mount SSH + point at the cluster + a DB:
docker run -p 7860:7860 \
  -e AQP_DEMO_OFFLINE= \
  -e AQP_HOFFMAN2_HOST=hoffman2 -e AQP_NNP_DIR=/nnps \
  -e AUTOQCHEM_DB_HOST=... -e AUTOQCHEM_DB_USER=... -e AUTOQCHEM_DB_PASSWORD=... \
  -v ~/.ssh:/root/.ssh:ro autoqchem-plus
```

## Dataset (HuggingFace Datasets)
Publish the descriptor corpus as Parquet shards + a dataset card via
`huggingface_hub` once a real dataset is assembled (Postgres → Parquet export).
