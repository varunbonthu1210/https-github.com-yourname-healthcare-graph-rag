#!/usr/bin/env bash
# Azure Container Apps deployment for Healthcare Graph RAG Platform
# Usage: ./deploy.sh --resource-group healthcare-rag-rg --location eastus
set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────────
RESOURCE_GROUP="healthcare-rag-rg"
LOCATION="eastus"
ENVIRONMENT_NAME="healthcare-rag-env"
APP_NAME="healthcare-graph-rag"
REGISTRY_NAME="healthcareragreg"
IMAGE_TAG="latest"

# ── Parse args ────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --resource-group) RESOURCE_GROUP="$2"; shift 2;;
    --location) LOCATION="$2"; shift 2;;
    --tag) IMAGE_TAG="$2"; shift 2;;
    *) echo "Unknown argument: $1"; exit 1;;
  esac
done

echo "Deploying Healthcare Graph RAG to Azure"
echo "  Resource Group: $RESOURCE_GROUP"
echo "  Location:       $LOCATION"
echo "  Image Tag:      $IMAGE_TAG"

# ── 1. Create resource group ──────────────────────────────────────────────────
echo ""
echo "Step 1: Creating resource group..."
az group create \
  --name "$RESOURCE_GROUP" \
  --location "$LOCATION" \
  --output none

# ── 2. Create Azure Container Registry ───────────────────────────────────────
echo "Step 2: Creating Azure Container Registry..."
az acr create \
  --resource-group "$RESOURCE_GROUP" \
  --name "$REGISTRY_NAME" \
  --sku Standard \
  --admin-enabled true \
  --output none

REGISTRY_URL="${REGISTRY_NAME}.azurecr.io"

# ── 3. Build and push Docker image ───────────────────────────────────────────
echo "Step 3: Building and pushing Docker image..."
az acr build \
  --registry "$REGISTRY_NAME" \
  --image "${APP_NAME}:${IMAGE_TAG}" \
  --file deployment/Dockerfile \
  .

# ── 4. Create Key Vault for secrets ──────────────────────────────────────────
echo "Step 4: Creating Azure Key Vault..."
KEYVAULT_NAME="${APP_NAME}-kv"
az keyvault create \
  --name "$KEYVAULT_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --location "$LOCATION" \
  --output none

# Store secrets in Key Vault
echo "  Storing secrets in Key Vault..."
az keyvault secret set --vault-name "$KEYVAULT_NAME" --name "anthropic-api-key" \
  --value "${ANTHROPIC_API_KEY:-placeholder}" --output none
az keyvault secret set --vault-name "$KEYVAULT_NAME" --name "neo4j-password" \
  --value "${NEO4J_PASSWORD:-healthcare_rag_pass}" --output none

# ── 5. Create Container Apps Environment ─────────────────────────────────────
echo "Step 5: Creating Container Apps Environment..."
az containerapp env create \
  --name "$ENVIRONMENT_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --location "$LOCATION" \
  --output none

# ── 6. Create Neo4j Container (or use managed service) ───────────────────────
echo "Step 6: Deploying Neo4j..."
az containerapp create \
  --name "neo4j" \
  --resource-group "$RESOURCE_GROUP" \
  --environment "$ENVIRONMENT_NAME" \
  --image "neo4j:5.15-community" \
  --target-port 7687 \
  --ingress "internal" \
  --env-vars "NEO4J_AUTH=neo4j/$(az keyvault secret show --vault-name $KEYVAULT_NAME --name neo4j-password --query value -o tsv)" \
  --cpu 1 --memory 2Gi \
  --min-replicas 1 --max-replicas 1 \
  --output none

# ── 7. Create Redis Cache ─────────────────────────────────────────────────────
echo "Step 7: Deploying Redis..."
az containerapp create \
  --name "redis" \
  --resource-group "$RESOURCE_GROUP" \
  --environment "$ENVIRONMENT_NAME" \
  --image "redis:7.2-alpine" \
  --target-port 6379 \
  --ingress "internal" \
  --cpu 0.5 --memory 1Gi \
  --min-replicas 1 --max-replicas 1 \
  --output none

# ── 8. Deploy Healthcare Graph RAG API ───────────────────────────────────────
echo "Step 8: Deploying Healthcare Graph RAG API..."
REGISTRY_PASSWORD=$(az acr credential show --name "$REGISTRY_NAME" --query passwords[0].value -o tsv)

az containerapp create \
  --name "$APP_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --environment "$ENVIRONMENT_NAME" \
  --image "${REGISTRY_URL}/${APP_NAME}:${IMAGE_TAG}" \
  --registry-server "$REGISTRY_URL" \
  --registry-username "$REGISTRY_NAME" \
  --registry-password "$REGISTRY_PASSWORD" \
  --target-port 8000 \
  --ingress "external" \
  --cpu 1 --memory 2Gi \
  --min-replicas 2 \
  --max-replicas 20 \
  --env-vars \
    "NEO4J_URI=bolt://neo4j:7687" \
    "NEO4J_USERNAME=neo4j" \
    "NEO4J_PASSWORD=secretref:neo4j-password" \
    "REDIS_URL=redis://redis:6379" \
    "ANTHROPIC_API_KEY=secretref:anthropic-api-key" \
    "APP_ENV=production" \
    "HIPAA_AUDIT_ENABLED=true" \
    "PROMETHEUS_ENABLED=true" \
    "LOG_LEVEL=INFO" \
  --secrets \
    "neo4j-password=keyvaultref:https://${KEYVAULT_NAME}.vault.azure.net/secrets/neo4j-password" \
    "anthropic-api-key=keyvaultref:https://${KEYVAULT_NAME}.vault.azure.net/secrets/anthropic-api-key" \
  --output none

# ── 9. Configure auto-scaling rules ──────────────────────────────────────────
echo "Step 9: Configuring autoscaling..."
az containerapp update \
  --name "$APP_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --scale-rule-name "http-scaling" \
  --scale-rule-type "http" \
  --scale-rule-metadata "concurrentRequests=50" \
  --output none

# ── 10. Retrieve deployment URL ───────────────────────────────────────────────
API_URL=$(az containerapp show \
  --name "$APP_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --query properties.configuration.ingress.fqdn \
  --output tsv)

echo ""
echo "Deployment Complete!"
echo "======================================"
echo "API URL:     https://${API_URL}"
echo "API Docs:    https://${API_URL}/docs"
echo "Health:      https://${API_URL}/api/v1/health"
echo "Metrics:     https://${API_URL}/metrics"
echo ""
echo "Resource Group: $RESOURCE_GROUP"
echo "Key Vault:      $KEYVAULT_NAME"
echo ""
echo "Next steps:"
echo "  1. Seed the knowledge graph: python data/seed_graph.py"
echo "  2. Run load tests: k6 run load_tests/k6_script.js -e BASE_URL=https://${API_URL}"
