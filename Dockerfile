# 1. Build the React frontend
FROM node:20 AS frontend-builder
WORKDIR /app

# Install dependencies first for caching layers
COPY package.json package-lock.json* ./
RUN npm install

# Copy source and build
COPY tsconfig.json vite.config.ts index.html postcss.config.js ./
COPY src/ ./src/
RUN npm run build

# 2. Build the Python backend
FROM python:3.11-slim

# System dependencies (OpenCV)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Setup HF user
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR $HOME/app

# Install python dependencies
COPY --chown=user requirements.txt .
# Install PyTorch with pip parameters for size optimization (optional but good practice)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend files
COPY --chown=user app.py model.py best_model.pth ./

# Copy compiled frontend from Stage 1
COPY --from=frontend-builder --chown=user /app/dist $HOME/app/dist

# Expose port (HF Spaces defaults to 7860)
EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
