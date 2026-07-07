Write-Host "🚀 Starting ApexTrust system..."

docker compose -f docker-compose.dev.yml down
docker compose -f docker-compose.dev.yml build
docker compose -f docker-compose.dev.yml up -d

Write-Host "⏳ Waiting for services..."
Start-Sleep -Seconds 15

docker exec -it segmentation_api python -m src.config.db_init

Write-Host "✅ SYSTEM READY"
Write-Host "API → http://localhost:8000"
Write-Host "Dashboard → http://localhost:8501"
Write-Host "MLflow → http://localhost:5000"