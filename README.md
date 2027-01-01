# Vehicle & Sentiment MLOps

A demo that wires a small FastAPI service to MLflow, Prometheus, Grafana and GitHub Actions. The sentiment model is trained on 40 rows, so read it for the wiring, not for the model.

[![CI/CD](https://github.com/mtbagatur/vehicle-sentiment-mlops/actions/workflows/pipeline.yml/badge.svg)](https://github.com/mtbagatur/vehicle-sentiment-mlops/actions)

> Read the full article on Medium: [Building a Production-Shaped MLOps Reference Setup from Scratch](https://medium.com/@mtbagatur/building-a-production-ready-mlops-system-from-scratch-4d91f75be673)

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   FastAPI Application                   │
│  /vehicles/*  (CRUD + sell/restock)                    │
│  /sentiment/predict   /sentiment/metrics               │
│  /health   /prometheus                                  │
└────────────────────┬────────────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        │            │            │
   ┌────▼───┐  ┌─────▼────┐ ┌───▼──────┐
   │MLflow  │  │Prometheus│ │ Grafana  │
   │:5000   │  │:9090     │ │ :3000    │
   └────────┘  └──────────┘ └──────────┘
```

## Stack

| Layer | Tool |
|---|---|
| API | FastAPI + Pydantic |
| ML | scikit-learn (TF-IDF + LogReg) |
| Experiment tracking | MLflow |
| Containerization | Docker + docker-compose |
| CI/CD | GitHub Actions |
| Metrics | Prometheus |
| Dashboards | Grafana |

## Quick Start

```bash
git clone https://github.com/mtbagatur/vehicle-sentiment-mlops
cd vehicle-sentiment-mlops
docker compose up --build
```

| Service | URL |
|---|---|
| API docs | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 (admin / mlops123) |
| Prometheus | http://localhost:9090 |

## API Endpoints

### Vehicle Inventory

```bash
# Create a car
curl -X POST http://localhost:8000/vehicles/cars \
  -H "Content-Type: application/json" \
  -d '{"vehicle_id":"c1","name":"Honda Civic","quantity":10,"price":25000,"num_doors":4,"is_electric":false}'

# Sell 3 units
curl -X POST http://localhost:8000/vehicles/c1/sell \
  -H "Content-Type: application/json" \
  -d '{"quantity":3}'

# List all vehicles
curl http://localhost:8000/vehicles/
```

### Sentiment Analysis

```bash
# Predict sentiment
curl -X POST http://localhost:8000/sentiment/predict \
  -H "Content-Type: application/json" \
  -d '{"texts":["I love this product","Terrible experience"]}'

# Model metrics
curl http://localhost:8000/sentiment/metrics
```

## Run Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

## CI/CD

On every push to `main`:
1. Run tests — pipeline stops if any test fails
2. Build Docker image tagged with commit SHA
3. Push to GitHub Container Registry, only when the repository variable `PUBLISH_IMAGE` is `true`
4. Deploy to server via SSH

Pushing needs the repository to have write access to the `vehicle-sentiment-api` package (package settings, Manage Actions access). Deployment also needs `DEPLOY_ENABLED` set to `true` and the secrets `SERVER_HOST`, `SERVER_USER` and `SSH_PRIVATE_KEY`. Without these variables CI still runs the tests and the Docker build, skips push and deploy, and stays green.

---

*Built by [Taha Bagatur](https://www.linkedin.com/in/mtbagatur) — MLOps & DevOps Engineer*