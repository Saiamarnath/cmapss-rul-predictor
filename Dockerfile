FROM python:3.11-slim

# One math thread per process: PyTorch would otherwise start one per host core and get throttled
# by the pod's CPU limit.
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

WORKDIR /app

# Dependencies first: this slow layer is rebuilt only when requirements-serve.txt changes.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# A numeric UID lets Kubernetes verify runAsNonRoot.
RUN useradd --create-home --uid 10001 ada

COPY src/ src/

USER 10001
EXPOSE 8000
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
