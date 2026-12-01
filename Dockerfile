FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn
COPY . .
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
ENV ORGLLM_DB=/data/orgllm.db
EXPOSE 8000
CMD ["sh", "-c", "[ -f \"$ORGLLM_DB\" ] || python -c \"import os, seed; seed.seed(os.environ['ORGLLM_DB'])\"; exec gunicorn --workers 1 --threads 4 --timeout 600 --bind 0.0.0.0:8000 'orgllm.app:create_app()'"]
