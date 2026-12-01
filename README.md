# PrivacyFilter GGUF Container

A containerized deployment of the OpenAI PrivacyFilter model in GGUF format, optimized for use with `transcribe.cpp` for Automatic Speech Recognition (ASR) pipelines.

## Overview

This project converts [OpenAI's PrivacyFilter](https://huggingface.co/openai/privacy-filter) from its original Hugging Face safetensors checkpoint to a quantized GGUF format suitable for deployment in production environments.

**Model Details:**
- **Architecture**: RoPE-based token classification model with banded attention
- **Parameters**: ~4M parameters
- **Input Format**: BF16 (reference quality) or Q4_K_M (quantized)
- **Privacy Labels**: 8 classes for PII detection
- **Attention Window**: 257 tokens
- **Band Size**: 128 tokens

## Features

- Containerized deployment using Red Hat UBI base images
- Multi-stage build for efficient model distribution
- Quantization support (BF16 reference → Q4_K_M quantized)
- Kubernetes-ready Containerfile configuration

## Repository Structure

```
container-privacy-filter/
├── README.md              # This file
├── Containerfile           # Multi-stage container build definition
├── download_model.py      # Downloads model from Hugging Face
├── convert-privacyfilter.py  # Converts HF checkpoint to GGUF format
├── debug_gguf.py          # Validates converted GGUF files
├── quantize.py            # Quantizes BF16 model to Q4_K_M
└── scripts/               # Download automation scripts
```

## Quick Start

### Prerequisites

- Python 3.11+
- pip
- Hugging Face account with access to OpenAI models

### Installation

```bash
# Clone this repository
git clone <repository-url>
cd container-privacy-filter

# Install dependencies
pip install huggingface-hub safetensors gguf torch numpy
```

### Usage

#### 1. Download the Model

```bash
export HUGGINGFACE_MODEL_REPO="openai/privacy-filter"
python download_model.py
```

This downloads the model to `/build/models/openai/` with the following files:
- `config.json` - Model hyperparameters
- `*.safetensors` - Model weights

#### 2. Convert to GGUF Format (BF16 Reference)

```bash
python convert-privacyfilter.py /build/models/openai \
    --outdir /converted \
    --reference-dtype BF16
```

Output: `/converted/privacy-filter-BF16.gguf` (~4MB)

#### 3. Quantize to Q4_K_M (Optional, Recommended for Production)

```bash
python quantize.py
```

This converts the BF16 reference model to a Q4_K_M quantized version:
- Input: `privacy-filter-bf16.gguf` (~4MB)
- Output: `privacy-filter-Q4_K_M.gguf` (~900KB)

#### 4. Validate the GGUF File

```bash
python debug_gguf.py /converted/privacy-filter-BF16.gguf
```

## Container Deployment

### Build the Container

```bash
docker build -t privacyfilter-gguf:latest .
```

### Run Locally

```bash
docker run --rm -v "$(pwd)":/build privacyfilter-gguf:latest /models/privacy-filter-Q4_K_M.gguf
```

### Kubernetes Deployment

The `Containerfile` is designed for Kubernetes deployment using Red Hat Quay or similar registries.

#### Build and Push to Registry

```bash
# Login to your registry
docker login quay.io

# Build with your organization's HuggingFace repo (optional override)
ARG HUGGINGFACE_MODEL_REPO="openai/privacy-filter"
docker build --build-arg HUGGINGFACE_MODEL_REPO="$HUGGINGFACE_MODEL_REPO" \
    -t myregistry/privacyfilter-gguf:latest .

# Push to registry
docker push myregistry/privacyfilter-gguf:latest
```

#### Kubernetes Deployment Example

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: privacyfilter-config
data:
  MODEL_PATH: "/models/privacy-filter-Q4_K_M.gguf"
  MODEL_REPO: "openai/privacy-filter"
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: privacyfilter-inference
spec:
  replicas: 1
  selector:
    matchLabels:
      app: privacyfilter
  template:
    metadata:
      labels:
        app: privacyfilter
    spec:
      serviceAccountName: model-server-sa
      containers:
      - name: privacyfilter
        image: myregistry/privacyfilter-gguf:latest
        imagePullPolicy: IfNotPresent
        command: ["/models/privacy-filter-Q4_K_M.gguf"]
        volumeMounts:
        - name: model-storage
          mountPath: /models
        env:
        - name: HUGGINGFACE_MODEL_REPO
          valueFrom:
            configMapKeyRef:
              name: privacyfilter-config
              key: MODEL_REPO
      volumes:
      - name: model-storage
        persistentVolumeClaim:
          claimName: model-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: privacyfilter-service
spec:
  selector:
    app: privacyfilter
  ports:
  - port: 8080
    targetPort: 8080
```

## Model Architecture Details

PrivacyFilter uses a specialized banded attention mechanism:

| Parameter | Value | Description |
|-----------|-------|-------------|
| Context Length | 257 | Maximum token sequence length |
| Hidden Size | 512 | Model hidden dimension |
| Attention Heads | 8 | Number of attention heads |
| KV Heads | 8 | Key-value head count |
| Head Dimension | 64 | Per-head dimension |
| RoPE Theta | 10,000 | Rotary embedding frequency base |
| Attention Window | 257 | Local attention window size |
| Band Size | 128 | Banded attention band width |

### Privacy Label Classes

The model classifies the following privacy-sensitive entities:
1. EMAIL_ADDRESS
2. PHONE_NUMBER
3. DATE_OF_BIRTH
4. IP_ADDRESS
5. POSTAL_ADDRESS
6. SSN
7. CREDIT_CARD_NUMBER
8. PASSWORD

## Quantization Options

| Type | File Size | Accuracy | Use Case |
|------|-----------|----------|----------|
| BF16 | ~4 MB | Reference | Development, validation |
| Q4_K_M | ~900 KB | High | Production deployment |
| Q8_0 | ~3.5 MB | Near-reference | Memory-constrained systems |

To quantize the model:
```bash
python quantize.py
```

## Supported Platforms

- **OS**: Linux (RHEL 9, Ubuntu 22.04+)
- **Python**: 3.11+
- **GPU**: Optional (via torch with CUDA)
- **Architecture**: x86_64, arm64

## Troubleshooting

### Hugging Face Token Required

Some models require authentication:
```bash
export HUGGINGFACE_TOKEN="your_hf_token_here"
```

### Insufficient Disk Space

Model files are ~4MB. Ensure at least 500MB free for intermediate downloads.

### Conversion Errors

If conversion fails, check:
- Python version (3.11+)
- Required packages installed
- Input directory contains `config.json` and `*.safetensors` files

## License

This containerization follows the license of the underlying OpenAI PrivacyFilter model (CC-BY-NC-SA-4.0). See the original model repository for licensing details.

## Contributing

Contributions are welcome! Please ensure:
1. Follow the existing code style
2. Update this README if adding new scripts
3. Test all scripts before submitting

## Related Projects

- [transcribe.cpp](https://github.com/ggerganov/whisper.cpp) - ASR engine using PrivacyFilter
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) - GGUF model library
- [gguf](https://github.com/ggerganov/gguf) - GGUF format library

## Support

For issues or questions:
- Check the original PrivacyFilter repository for model-specific questions
- Review container logs with `docker logs <container-id>`
- Verify model file integrity with `python debug_gguf.py <path-to-gguf>`
