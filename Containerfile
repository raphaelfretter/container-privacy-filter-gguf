# PrivacyFilter GGUF Container for Kubernetes deployment
# Converts OpenAI PrivacyFilter from safetensors to BF16 GGUF format
# Produces reference model (~4MB) in final image

FROM registry.access.redhat.com/ubi9/python-311:latest AS builder

USER root

LABEL org.opencontainers.image.source="https://github.com/MooseStack/container-packaged-ai-models"
LABEL org.opencontainers.image.description="OpenAI PrivacyFilter GGUF for transcribe.cpp ASR (BF16 reference)"
LABEL org.opencontainers.image.title="PrivacyFilter"

WORKDIR /build

ARG HUGGINGFACE_MODEL_REPO="openai/privacy-filter"
ENV HUGGINGFACE_ALLOW_PATTERNS="*,config.json,model.safetensors*"

# Install all dependencies needed for download and convert
RUN pip install --no-cache-dir huggingface-hub safetensors gguf torch numpy

COPY download_model.py .
COPY scripts/ scripts/
COPY convert-privacyfilter.py .

## STAGE 1: Download model from Hugging Face to /build/models/openai/
ENV HUGGINGFACE_MODEL_REPO=${HUGGINGFACE_MODEL_REPO}
RUN mkdir -p /build/models/openai && \
    python download_model.py && \
    ls -lh /build/models/openai/*.safetensors

## STAGE 2: Convert PrivacyFilter to GGUF BF16 reference format
# Input: /build/models/openai (safetensors + config.json)
# Output: /converted/privacy-filter-BF16.gguf (matching granite5_ctc pattern)
RUN mkdir -p /converted && \
    python convert-privacyfilter.py "/build/models/openai" --outdir /converted --reference-dtype BF16 && \
    ls -la /converted

## STAGE 3: Final slim stage - copy only the reference GGUF model
FROM registry.access.redhat.com/ubi9/ubi-micro:9.4

LABEL org.opencontainers.image.source="https://github.com/MooseStack/container-packaged-ai-models"
LABEL org.opencontainers.image.description="OpenAI PrivacyFilter GGUF for transcribe.cpp ASR (BF16 reference)"
LABEL org.opencontainers.image.title="PrivacyFilter"

# Copy the converted model from builder stage
COPY --from=builder /converted/*.gguf /models/

RUN chmod -Rf 775 /models && \
    ls -lh /models/*.gguf

USER 1001
