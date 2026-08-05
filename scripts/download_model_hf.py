import logging

from huggingface_hub import snapshot_download

logging.basicConfig(level=logging.INFO)

snapshot_download(
    repo_id="ibm-granite/granite-4.1-3b",
    local_dir="./models/granite-4.1-3b",
)

print("Done!")
