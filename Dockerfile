# Use the official Meta-provided base image
FROM ghcr.io/meta-pytorch/openenv-base:latest

# Set the working directory
WORKDIR /app

# Ensure we have root permissions for installations
USER root

# Install system dependencies (git/curl often needed by validators)
RUN apt-get update && apt-get install -y git curl && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files into /app
COPY . .

# CRITICAL: Set PYTHONPATH so 'server' and 'models' are discoverable by the validator
ENV PYTHONPATH="/app"
ENV PYTHONUNBUFFERED=1

# Hugging Face mandatory port
EXPOSE 7860

# Run the server on port 7860
CMD ["python", "-m", "uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]