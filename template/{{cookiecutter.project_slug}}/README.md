# {{ cookiecutter.project_slug }}

Generated from the ADA-Ops template. Replace `load_data()` in `src/data.py` and `BaselineModel`
in `src/model.py`; registry, gate, API, tests, image and manifests work as they are.

```powershell
pip install -r requirements-dev.txt
pytest
mlflow server --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow.db --allowed-hosts "localhost:*,127.0.0.1:*,host.docker.internal:*"
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python -m src.train
python -m src.gate
$env:MODEL_URI = "models:/{{ cookiecutter.model_name }}@champion"
uvicorn src.serve:app --port 8000
docker build -t {{ cookiecutter.project_slug }}:0.1.0 .
kubectl apply -f k8s/
```
