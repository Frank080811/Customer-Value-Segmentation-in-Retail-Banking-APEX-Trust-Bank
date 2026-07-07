#!/bin/bash

echo "🚀 Starting ApexTrust system..."

# Stop old containers
docker compose -f docker-compose.dev.yml down

# Build fresh images
docker compose -f docker-compose.dev.yml build

# Start all services
docker compose -f docker-compose.dev.yml up -d

echo "⏳ Waiting for services..."
sleep 15

# Initialize DB tables
docker exec -it segmentation_api python -m src.config.db_init

echo "✅ SYSTEM READY"

echo "🌐 API: http://localhost:8000"
echo "📊 Dashboard: http://localhost:8501"
echo "📈 MLflow: http://localhost:5000"