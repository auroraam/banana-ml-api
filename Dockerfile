# Gunakan base image Python 3.10
FROM python:3.10-slim

# Set working directory di dalam container
WORKDIR /app

# Copy file requirements dulu
COPY requirements.txt requirements.txt

# Install library
RUN pip install --no-cache-dir -r requirements.txt

# Copy semua file proyek (main.py, model.cbm, dll)
COPY . .

# Perintah untuk menjalankan server
# 0.0.0.0 agar bisa diakses dari luar container
# Port 8080 adalah port standar yang didengar Render/Cloud Run
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]