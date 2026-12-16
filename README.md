# ADA-Ops: serving turbofan RUL predictions on Kubernetes

**ADA** (Adaptive Degradation Analytics) predicts how many cycles a turbofan engine has left
(remaining useful life, RUL) from its last 50 cycles of sensor data. It uses NASA's CMAPSS dataset
and an MS-TCT-Condition network: multi-scale CNN, dilated TCN, Transformer, and an embedding of the
flight condition.

**ADA-Ops** is the path from training to a running service: tracked experiments, a model registry,
a promotion gate, an API, a container, CI and Kubernetes. The original Streamlit app still works;
see [Streamlit app](#streamlit-app).

## Architecture

```mermaid
flowchart LR
    subgraph Train["Train (laptop or GPU)"]
        D[(CMAPSS files)] --> S["split by engine"] --> P["fit scaler on<br/>train engines only"] --> T["src/train.py"]
    end
    subgraph MLflow["MLflow server"]
        R[(runs + metrics)]
        C["ada-rul @challenger"]
        G{"src/gate.py<br/>2% better?"}
        CH["ada-rul @champion"]
        C --> G -- yes --> CH
    end
    subgraph K8s["Kubernetes, namespace ada"]
        CM["ConfigMap<br/>+ Secret"] --> PODS["Deployment ada-api<br/>2 pods"]
        SVC["Service"] --> PODS
    end
    subgraph CI["GitHub Actions"]
        TEST["ruff + pytest"] -- main only --> GHCR[(GHCR image)]
    end
    T --> R
    T --> C
    CH -- "loaded at pod start" --> PODS
    GHCR -. "image (kind uses a local build)" .-> PODS
    U[Client] -- "POST /predict" --> SVC
    PROM[Prometheus] -. "GET /metrics" .-> PODS
```

| File | Job |
|---|---|
| `src/data.py` | Load CMAPSS, split by engine, scale per flight condition, cut windows |
| `src/model.py` | The network, and the `RULModel` interface (`load`, `predict`) |
| `src/mlflow_model.py` | MLflow pyfunc wrapper around any `RULModel` |
| `src/train.py` | Train, log, register as `@challenger` |
| `src/gate.py` | Promote to `@champion` if 2% better, or roll back |
| `src/serve.py` | FastAPI: `/health`, `/predict`, `/metrics` |
| `src/drift.py` | KS test per sensor against a reference dataset |
| `src/pipeline.py` | Old import path, used by the Streamlit app |
| `k8s/`, `scripts/` | Manifests, kind setup, demo request |
| `template/` | Cookiecutter that generates this layout for a new model |

---

# Standard operating procedure

Commands are for Windows PowerShell, run from the repo root. On Linux or macOS, use
`source .venv/bin/activate` and `export NAME=value` instead of `$env:NAME = "value"`.

## 1. Setup

Needs Python 3.11 or 3.12, Docker Desktop, kubectl and kind (`winget install Kubernetes.kind`).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pytest
```

Download NASA CMAPSS ([Kaggle mirror](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps)) and put `train_FD00x.txt`, `test_FD00x.txt` and
`RUL_FD00x.txt` in `data/` (git ignores it), or pass `--data-dir`.

## 2. Start MLflow

In its own terminal; leave it running.

```powershell
mkdir mlflow-data -Force
mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow-data/mlflow.db --artifacts-destination mlflow-data/artifacts --allowed-hosts "localhost:*,127.0.0.1:*,host.docker.internal:*"
```

`--allowed-hosts` matters: MLflow rejects unknown Host headers, and containers connect as
`host.docker.internal`. UI: http://localhost:5000

## 3. Train and register

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python -m src.train --data-dir data --fd 1 --epochs 35
```

This logs parameters, `val_rmse`, `test_rmse`, `test_cmapss_score` and the model, and registers a
new `ada-rul` version as `@challenger`. Use `--epochs 3` for a quick smoke test.

Results on FD001 (CPU, seed 42, RUL capped at 100):

| Epochs | val RMSE | test RMSE | test CMAPSS score | Time |
|---|---|---|---|---|
| 3 (smoke test) | 43.30 | 44.87 | 5400 | 2 min |
| 35 | 8.97 | 9.79 | 132 | 15 to 35 min |

The test metrics use the official test set, one prediction per engine, with the true RUL capped
at 100. Many papers cap at 125, so don't compare these numbers with theirs directly.

## 4. Gate

The gate compares accuracy only. First check that the challenger loads in the serving image (build
it as in step 6), because a model can score well and still fail to load there:

```powershell
docker run --rm -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 ada-ops:0.1.0 python -c "import mlflow.pyfunc as p; p.load_model('models:/ada-rul@challenger'); print('loads OK')"
```

Then compare and promote:

```powershell
python -m src.gate
```

Promotes `@challenger` to `@champion` if there is no champion, or if its `val_rmse` is at least 2%
lower. Exit code 1 means rejected, so a pipeline stops there. It refuses to compare models trained
on different data or splits.

## 5. Run the API locally

```powershell
$env:MODEL_URI = "models:/ada-rul@champion"
uvicorn src.serve:app --port 8000
```

In a second terminal:

```powershell
python scripts/sample_request.py --data-dir data --engine 1
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/metrics
```

`/predict` takes `{"sensors": [[24 numbers] x 50]}`: 50 cycles, oldest first, each
`op1..op3, s1..s21` in raw units. Anything else gets a 422. Interactive docs: http://localhost:8000/docs

## 6. Docker

```powershell
docker build -t ada-ops:0.1.0 .
docker run --rm -p 8000:8000 -e MODEL_URI=models:/ada-rul@champion -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 ada-ops:0.1.0
```

## 7. Deploy to kind

MLflow must be running and have a champion. All in one:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/kind-setup.ps1
```

The same by hand:

```powershell
docker build -t ada-ops:0.1.0 .
kind create cluster --name ada --config scripts/kind-config.yaml
kind load docker-image ada-ops:0.1.0 --name ada
kubectl apply -f k8s/
kubectl -n ada rollout status deployment/ada-api
```

Use it:

```powershell
kubectl -n ada port-forward svc/ada-api 8000:80
```

Port-forward stays tied to one pod, so start it again after every rollout. Creating the cluster also
switches kubectl to the `kind-ada` context; `kubectl config use-context <name>` switches back.

**Release a new model** (same image): train, gate, then restart so pods load the new champion.

```powershell
kubectl -n ada rollout restart deployment/ada-api
```

**Release new code:** build and `kind load` a new tag, update `image:` in `k8s/30-deployment.yaml`,
then `kubectl apply -f k8s/`. Use a new tag every time, or rollback has nothing to go back to.

Remove everything: `kind delete cluster --name ada`

## 8. Rollback

Code and model are released separately, so they roll back separately. First decide which one broke.

**Bad image or manifest:** go back to the previous pod template.

```powershell
kubectl -n ada rollout undo deployment/ada-api
```

Then revert the tag in `k8s/30-deployment.yaml` too, or the next `kubectl apply` brings it back.

**Bad model:** `rollout undo` won't help, because old and new pods both ask for `@champion`. Move
the alias back, then restart. Find the previous version number in the MLflow UI.

```powershell
python -m src.gate --rollback-to 1
kubectl -n ada rollout restart deployment/ada-api
```

**Confirm:** `/health` returns `model_run_id`, the MLflow run of the model that pod holds.

## 9. Drift check

```powershell
python -m src.drift --data-dir data
```

A feature counts as drifted if the KS test is significant after Bonferroni correction *and* the gap
is above 0.1. FD002 against FD001 gives 24 of 24, because FD002 flies six operating conditions and
FD001 one. That is a change of regime, not wear, and shows why an FD001 model shouldn't serve FD002.

## 10. Troubleshooting

Start with `kubectl -n ada get pods`, then `describe pod <name>` and `logs <name>`.

| Symptom | Cause | Fix |
|---|---|---|
| `ImagePullBackOff` | Image isn't in the cluster; kind can't see local Docker images | `kind load docker-image ada-ops:0.1.0 --name ada`, and check the tag matches |
| `CrashLoopBackOff`, log says alias or model `not found` | No model has been promoted | Run `src.train`, then `src.gate` |
| `CrashLoopBackOff`, log says `Max retries exceeded` | Pod can't reach MLflow | Start MLflow, check `MLFLOW_TRACKING_URI` in the ConfigMap |
| `CrashLoopBackOff`, log says `403` or `Invalid Host header` | MLflow rejects `host.docker.internal` | Start MLflow with `--allowed-hosts` as in step 2 |
| `kind create cluster` fails, kubelet unhealthy | Docker Desktop uses cgroup v1 | Pass `--config scripts/kind-config.yaml` |

Also: changed the ConfigMap or the champion and nothing happened? Pods read both only at start. Run
`kubectl -n ada rollout restart deployment/ada-api`.

## CI

`.github/workflows/ci.yml` runs ruff and pytest on every push. On `main` only, it then builds the
image and pushes it to `ghcr.io/saiamarnath/ada-ops`, tagged with the commit SHA and `latest`.

## New project from the template

```powershell
pip install cookiecutter==2.7.1
cookiecutter template
```

Install it outside this project's virtual environment so the pinned versions stay untouched.

## Known limits

- Validation data picks the champion, so `val_rmse` is slightly optimistic. Judge by the test metrics.
- The load check in step 4 is manual; the gate doesn't enforce it. If a model that can't load is
  promoted, the rollout stalls and the old pods keep serving.
- The wrapper is stored with the model, but imports `src/` from the image. A change to
  `src/model.py` or `src/data.py` needs a new image as well as a new model.
- A pod can't start while MLflow is down. Running pods are unaffected.
- SQLite and a laptop MLflow are for the demo. Production needs Postgres, object storage and a login.

---

# Streamlit app

```powershell
pip install -r requirements.txt
streamlit run app.py
```

It uses the models in `models/`, trained on Kaggle and deployed on Render; see [SETUP.md](SETUP.md).
It doesn't use MLflow. Those models were trained with the notebook's original pipeline, which fitted
the scalers on all engines before splitting, so the RMSE in the app is slightly optimistic and not
comparable with the results above.

Upload format: CMAPSS rows (`id, cycle, op1..op3, s1..s21`), no header, at least 50 cycles of one
engine.
