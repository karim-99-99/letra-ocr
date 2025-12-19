FROM python:3.10-slim

# Install system dependencies for PaddleOCR and health checks
RUN apt-get update && apt-get install -y \
        build-essential \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        libgl1 \
        libgomp1 \
        gcc \
        curl \
        && rm -rf /var/lib/apt/lists/*

# Set environment variables for headless operation (avoids needing X server)
ENV QT_QPA_PLATFORM=offscreen
ENV OPENCV_IO_ENABLE_OPENEXR=0

WORKDIR /app

# Copy requirements first for better Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app.py .

# Create directory for temporary uploads (if needed)
RUN mkdir -p /tmp

# Expose port
EXPOSE 9000

# Command to run FastAPI
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9000"]
