#!/usr/bin/env python3
"""Stream ONE Hugging Face repo -> Cloudflare R2, chunked (no full file on
disk), resumable (skip files already in R2). Args: <repo> <label>.
Creds from env: HF_TOKEN, R2_* . Runs on GitHub's cloud — never a local Mac."""
import os, sys, requests, boto3
from botocore.config import Config

repo, label = sys.argv[1], sys.argv[2]
HF = os.environ["HF_TOKEN"]; BUCKET = os.environ["R2_BUCKET_PRIVATE"]
s3 = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"],
    aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
    region_name="auto", config=Config(retries={"max_attempts": 5}))
H = {"Authorization": f"Bearer {HF}"}; PART = 64*1024*1024
slug = repo.split("/")[-1].lower()

def exists(key, size):
    try: return s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"] == size
    except Exception: return False

r = requests.get(f"https://huggingface.co/api/models/{repo}?blobs=true", headers=H, timeout=60)
r.raise_for_status()
fs = [(s["rfilename"], s.get("size")) for s in r.json().get("siblings", [])]
print(f"[{label}] {repo}: {len(fs)} files, {sum(s or 0 for _,s in fs)/1e9:.1f} GB", flush=True)

for fn, size in fs:
    key = f"models/{label}/{slug}/{fn}"
    if size and exists(key, size):
        print(f"  skip {fn}", flush=True); continue
    print(f"  -> {fn} ({(size or 0)/1e9:.2f} GB)", flush=True)
    with requests.get(f"https://huggingface.co/{repo}/resolve/main/{fn}", headers=H, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        mp = s3.create_multipart_upload(Bucket=BUCKET, Key=key); parts=[]; n=0; buf=b""
        try:
            for chunk in resp.iter_content(chunk_size=8*1024*1024):
                buf += chunk
                if len(buf) >= PART:
                    n += 1; p = s3.upload_part(Bucket=BUCKET, Key=key, PartNumber=n, UploadId=mp["UploadId"], Body=buf)
                    parts.append({"PartNumber": n, "ETag": p["ETag"]}); buf=b""
            n += 1; p = s3.upload_part(Bucket=BUCKET, Key=key, PartNumber=n, UploadId=mp["UploadId"], Body=buf)
            parts.append({"PartNumber": n, "ETag": p["ETag"]})
            s3.complete_multipart_upload(Bucket=BUCKET, Key=key, UploadId=mp["UploadId"], MultipartUpload={"Parts": parts})
        except Exception:
            s3.abort_multipart_upload(Bucket=BUCKET, Key=key, UploadId=mp["UploadId"]); raise
print("DONE", repo, flush=True)
