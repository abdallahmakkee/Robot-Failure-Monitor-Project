# Failure-monitor API in a container (Checklist task 09, Christia; API by Abdallah, task 05).
#
# Serves the selection memo's frozen model: serving/monitor.py loads configs/frozen_model.json and refuses a model
# file whose SHA-256 does not match, so build the image only after the freeze (scripts/select_and_freeze.py --freeze).
# No data is copied in: the frozen bundle carries the model, threshold and calibrator.
#
#   docker build -t robot-failure-monitor .
#   docker run --rm -p 8000:8000 robot-failure-monitor
#   then open http://127.0.0.1:8000/docs
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# LightGBM needs the OpenMP runtime, which the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Same pinned versions as requirements.txt (tests/test_docker_files.py checks this), so the frozen bundles load
# with the scikit-learn and LightGBM versions they were saved with.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY configs/ configs/
COPY features/ features/
COPY scripts/ scripts/
COPY serving/ serving/
COPY models/ models/

EXPOSE 8000
RUN useradd --create-home monitor
USER monitor
CMD ["uvicorn", "serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
