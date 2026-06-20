# Dark-Vessel Patrol -- reproducible training + serving image.
FROM python:3.11-slim

WORKDIR /app

# System deps for matplotlib/scipy wheels are already in the slim image's
# manylinux wheels; no apt needed for the pinned versions.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: serve the API. Override to train, e.g.:
#   docker run dark-vessel-patrol python train.py
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
