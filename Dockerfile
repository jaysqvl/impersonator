# Dockerfile, Image, Container

# Dockerfile
# A blueprint for building Docker images

# Image
# A template for running containers

# Container
# The actual running process where we have a package project running

FROM python:3.11.16-bookworm@sha256:b99029c95d3d37fb1e4e76d287f7984373dca77c665885986e31b2c95260c13c

# Set the working directory
WORKDIR /usr/src/app

COPY src/ .

RUN pip install --no-cache-dir --require-hashes -r requirements.txt

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

ENTRYPOINT ["streamlit", "run", "script.py", "--server.port=8501", "--server.address=0.0.0.0"]