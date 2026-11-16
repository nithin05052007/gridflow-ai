# GridFlow-AI Docker Deployment Container
FROM python:3.10-slim

WORKDIR /app

# Install system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Expose ports for Streamlit (8501) and FastAPI (8000)
EXPOSE 8501 8000

# Default command: launch the Streamlit Digital Twin UI
CMD ["streamlit", "run", "app_simulator.py", "--server.port=8501", "--server.address=0.0.0.0"]
