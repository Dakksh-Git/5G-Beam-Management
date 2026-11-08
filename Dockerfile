# CPU image. Default command runs the no-data test suite.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=/app/scripts
WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[dev]"
COPY . .
CMD ["pytest", "-m", "not data and not slow"]
