FROM python:3.10-slim

WORKDIR /opt/model

RUN pip install --no-cache-dir numpy pillow scikit-learn
RUN PYTORCH_URL="https://download.""pytorch.org/whl/cpu" && pip install --no-cache-dir torch --index-url "$PYTORCH_URL"

COPY predict.py /opt/model/predict.py
COPY kolf_v4_championship_unet.pt /opt/model/kolf_v4_championship_unet.pt
COPY kolf_15clue_model_v3.pkl /opt/model/kolf_15clue_model_v3.pkl

ENTRYPOINT ["python3", "/opt/model/predict.py"]
