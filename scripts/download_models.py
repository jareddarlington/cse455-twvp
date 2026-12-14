"""Download model weights into $HF_HOME (project-scoped, on scratch).

token=False: the stored HF token on this account is expired and 401s even public repos.
Retries: scrubbed near its fileset limit throws sporadic EDQUOT; snapshot_download resumes.
Usage: python scripts/download_models.py [repo_id ...]
"""
import sys
import time

from huggingface_hub import snapshot_download

DEFAULT = ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-27B"]  # student, teacher

for repo in sys.argv[1:] or DEFAULT:
    for attempt in range(1, 9):
        try:
            path = snapshot_download(repo, token=False, max_workers=2)  # few connections: shared proxy
            print(repo, "->", path, flush=True)
            break
        except OSError as e:
            print(f"{repo}: attempt {attempt} failed: {e}; retrying in 60s", flush=True)
            time.sleep(60)
    else:
        sys.exit(f"giving up on {repo}")
