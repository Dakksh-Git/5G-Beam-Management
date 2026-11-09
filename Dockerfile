# CPU image for the v2 code: tests by default, the beam-prediction service on request.
#
#   docker build -t beammgmt:v2 .
#   docker run --rm beammgmt:v2                                   # no-data test suite
#   docker run --rm -p 8000:8000 -v "<repo>/outputs/v2/e5/models:/models:ro" beammgmt:v2 \
#       python scripts/v2_serve.py --model /models/S34/ft_2_seed0.int8.onnx --scenario S34 --host 0.0.0.0 --port 8000
#
# Data, outputs and the demo data (DeepSense-derived, CC BY-NC-ND) are not in the image (.dockerignore); only the
# per-scenario boresight calibrations (outputs/v2/e2b/e2_results.json) are, for --scenario. Models are mounted read-only.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=/app/scripts
WORKDIR /app
# torch pinned to the version that produced the committed v2 results (2.6.0); newer torch changes the training
# numerics and fails tests/v2/test_pipeline_e3.py::test_control_path_is_bit_identical_to_pre_e3_code.
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[dev,serve]"
COPY . .
EXPOSE 8000
CMD ["pytest", "-m", "not data and not slow"]
