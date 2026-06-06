# EDGAR + PIT-archive MCP connectors — one image, command selects the service.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py archive_server.py archiver.py ./
ENV MCP_TRANSPORT=http HOST=0.0.0.0
# Provide at deploy time:
#   SEC_EDGAR_USER_AGENT="Jane Doe jane@example.com"
# Override CMD per service:
#   EDGAR   -> python server.py          (PORT 8000)
#   ARCHIVE -> python archive_server.py  (PORT 8001, needs persistent ARCHIVE_DB_PATH volume)
CMD ["python", "server.py"]
