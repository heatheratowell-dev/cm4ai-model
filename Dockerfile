FROM python:3.10-slim

WORKDIR /opt/model

RUN pip install --no-cache-dir numpy pillow transformers torch
RUN python3 -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('facebook/esm2_t6_8M_UR50D').save_pretrained('/opt/model/esm2_cache'); AutoModel.from_pretrained('facebook/esm2_t6_8M_UR50D').save_pretrained('/opt/model/esm2_cache')"

COPY predict.py /opt/model/predict.py
COPY kolf_v5_esm_unet.pt /opt/model/kolf_v5_esm_unet.pt

ENTRYPOINT ["python3", "/opt/model/predict.py"]
