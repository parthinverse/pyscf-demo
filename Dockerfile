FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYSCF_TMPDIR=/tmp

# Runtime OpenMP library used by PySCF and SciPy/NumPy binary wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies before copying source to keep layer caching effective.
COPY requirements.txt pyproject.toml README.md LICENSE ./
RUN python -m pip install --upgrade pip \
    && pip install -r requirements.txt

COPY src ./src
COPY tests ./tests
COPY examples ./examples

RUN pip install --no-deps . \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

CMD ["pyscf-demo", "demo"]
