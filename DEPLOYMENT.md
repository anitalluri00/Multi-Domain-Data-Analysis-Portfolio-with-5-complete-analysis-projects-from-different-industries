# Deployment guide

## Local development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run multi_domain_analysis_app.py
```

Open `http://localhost:8501`.

## Docker

```bash
docker compose up --build
```

Stop the service with:

```bash
docker compose down
```

The container health endpoint is `/_stcore/health`. Kaggle credentials should be stored in environment variables or Streamlit secrets, never in the repository.

## Streamlit Community Cloud

1. Push the repository to GitHub.
2. Create a Streamlit Community Cloud app.
3. Set the main file to `multi_domain_analysis_app.py`.
4. Add required secrets under the app's **Secrets** settings.
5. Verify the app with a local CSV upload before relying on Kaggle downloads.

For Kaggle downloads, configure the standard Kaggle environment variables or a `~/.kaggle/kaggle.json` secret. SQLite experiment history is suitable for a single instance and should be migrated to Azure SQL or PostgreSQL for multi-instance deployments.

## Azure Container Apps

Build and push an image to Azure Container Registry:

```bash
az acr build \
  --registry <registry-name> \
  --image multi-domain-analysis:<tag> \
  .
```

Create the Container App:

```bash
az containerapp up \
  --name multi-domain-analysis \
  --resource-group <resource-group> \
  --environment <environment-name> \
  --ingress external \
  --target-port 8501 \
  --image <registry-name>.azurecr.io/multi-domain-analysis:<tag>
```

Configure secrets in Container Apps rather than `Dockerfile` or source code:

```bash
az containerapp secret set \
  --name multi-domain-analysis \
  --resource-group <resource-group> \
  --secrets kaggle-username=<username> kaggle-key=<key>
```

For production MLOps, use managed storage and an external database. Configure persistent storage only if it is required, and ensure the application has an Azure-managed identity.
