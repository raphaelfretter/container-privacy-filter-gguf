import os
from huggingface_hub import snapshot_download


def main():
    repo_id = os.getenv("HUGGINGFACE_MODEL_REPO").lower()
    raw_patterns = os.getenv("HUGGINGFACE_ALLOW_PATTERNS", "*")
    allow_patterns = [p.strip() for p in raw_patterns.split(",") if p.strip()]
    print(f"Downloading model from Hugging Face repository: {repo_id}")
    print(f"Allow patterns: {allow_patterns}")
    if not repo_id:
        raise EnvironmentError("HUGGINGFACE_MODEL_REPO environment variable is not set.")

    snapshot_download(
        repo_id=repo_id,
        local_dir="/build/models/openai",  # Changed to match Containerfile path
        allow_patterns=allow_patterns,
    )

    print(f"Downloaded model files:")
    import subprocess
    result = subprocess.run(["ls", "-lh", "/build/models/openai/"], capture_output=True, text=True)
    print(result.stdout)


if __name__ == "__main__":
    main()
