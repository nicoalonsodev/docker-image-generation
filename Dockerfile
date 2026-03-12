# Base oficial RunPod con CUDA 12.1 + Python 3.11
FROM runpod/base:0.6.2-cuda12.1.0

WORKDIR /app

# Dependencias del sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget \
    && rm -rf /var/lib/apt/lists/*

# Dependencias Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el handler
COPY handler.py .
COPY test_input.json .

# El modelo se descarga al primer arranque y queda cacheado
# en el Network Volume de RunPod (configurado en el Template)
CMD ["python3", "-u", "handler.py"]
