# AAVAIL Capstone (Part 3) — Revenue Forecasting API

This repo provides a Dockerized Flask API with:
- `/train` endpoint to train country-specific models
- `/predict` endpoint to forecast **next 30 days revenue** given **country + date**
- `/logfile/<filename>` endpoint to fetch logs
- Unit tests for API, model, and logging
- A simple monitoring script reading logs

## 1) Put your data in place
Place capstone training JSON files here:

```
data/cs-train/*.json
```

## 2) Run locally (optional)
```bash
pip install -r requirements.txt
python app.py
```

In another terminal:
```bash
curl http://localhost/health
curl -X POST http://localhost/train -H "Content-Type: application/json" -d '{"mode":"test"}'
curl -X POST http://localhost/predict -H "Content-Type: application/json" -d '{"mode":"test","country":"all","year":2011,"month":12,"day":1}'
```

## 3) Run tests (single script)
```bash
python run-tests.py
```

## 4) Run monitoring
```bash
python monitoring.py
```

## 5) Build + run with Docker
```bash
docker build -t aavail-capstone .
docker run -p 80:80 aavail-capstone
```

Then:
```bash
curl http://localhost/health
```

## Notes
- Test isolation uses environment variables `MODEL_DIR` and `LOG_DIR`.
- If the sample date in tests (2011-12-01) is not in your dataset, change it in `unittests/ApiTests.py` and `unittests/ModelTests.py` to a valid date.
