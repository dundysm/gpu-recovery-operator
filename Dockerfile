FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/* \
 && curl -fsSLo /usr/local/bin/kubectl https://dl.k8s.io/release/v1.33.0/bin/linux/amd64/kubectl && chmod +x /usr/local/bin/kubectl
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY config ./config
COPY scenarios ./scenarios
COPY ui ./ui
RUN pip install --no-cache-dir -e .
ENTRYPOINT ["gro"]
