FROM python:3.10

WORKDIR /app

# Install necessary system dependencies
RUN apt-get update && apt-get install -y \
    cmake \
    build-essential \
    libboost-all-dev \
    libopenblas-dev \
    libx11-dev \
    libgtk-3-dev \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --upgrade pip

# Install specific Python dependencies
RUN pip install numpy==1.26.4 opencv-python dlib torch torchvision tqdm pillow flask

# Copy project files and directories
COPY app.py /app/
COPY network /app/network
COPY dataset /app/dataset
COPY pretrained_models /app/pretrained_models
COPY templates /app/templates

# Create input and output folders
RUN mkdir -p /app/input /app/output

# Run your app.py by default
CMD ["python", "app.py"]
