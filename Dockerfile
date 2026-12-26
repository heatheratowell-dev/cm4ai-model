FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir joblib numpy pillow scikit-learn

COPY predict.py /app/predict.py
ENTRYPOINT ["python", "/app/predict.py"]

