FROM python:3.10-slim

WORKDIR /opt/model

RUN pip install --no-cache-dir numpy pillow scikit-learn

COPY predict.py /opt/model/predict.py
COPY kolf_15clue_model_v3.pkl /opt/model/kolf_15clue_model_v3.pkl

ENTRYPOINT ["python3", "/opt/model/predict.py"]
