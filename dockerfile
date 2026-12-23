FROM python:3.13-slim

WORKDIR /app

# CPU-only torch first. The default Linux wheel pulls several GB of CUDA libraries we cannot use here.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/

# Models are NOT baked into the image: they come from a mounted cache (see the run command)
ENV HF_HOME=/models

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]