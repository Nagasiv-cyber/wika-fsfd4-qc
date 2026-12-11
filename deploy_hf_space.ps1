param(
    [Parameter(Mandatory=$true)]
    [string]$RepoId,
    [switch]$Private
)

$ErrorActionPreference = "Stop"
$projWsl = "/mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector"
$py = "/home/adminstrator/eagle-env/bin/python"

$uploadPy = @'
import os, sys
from huggingface_hub import HfApi, get_token

repo_id = sys.argv[1]
private = sys.argv[2] == "1"
proj = sys.argv[3]

if not get_token():
    print("ERROR: Not logged into Hugging Face. Run: wsl -d Ubuntu-22.04 -- /home/adminstrator/eagle-env/bin/huggingface-cli login")
    sys.exit(2)

api = HfApi()
api.create_repo(
    repo_id=repo_id,
    repo_type="space",
    space_sdk="docker",
    private=private,
    exist_ok=True,
)
api.upload_folder(
    repo_id=repo_id,
    repo_type="space",
    folder_path=proj,
    allow_patterns=[
        "Dockerfile",
        "requirements.docker.txt",
        "railway.toml",
        "render.yaml",
        "README.md",
        "web_app.py",
        "seg_runtime.py",
        "guided_flow.py",
        "checkpoints/wika_yolo11m_seg_v7/*",
        "sample_photos/*",
    ],
)
owner, space = repo_id.split("/", 1) if "/" in repo_id else (repo_id, "")
direct_url = f"https://{owner.lower()}-{space.lower()}.hf.space".replace("_", "-") if space else ""
print(f"Deployed! Space page: https://huggingface.co/spaces/{repo_id}")
if direct_url:
    print(f"Direct phone HTTPS URL (use on mobile for camera & PWA): {direct_url}")
'@

$tmp = "/tmp/hf_deploy_wika.py"
$privFlag = if ($Private) { "1" } else { "0" }
$b64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($uploadPy))
wsl -d Ubuntu-22.04 -- $py -c "import base64; open('$tmp','wb').write(base64.b64decode('$b64'))"
wsl -d Ubuntu-22.04 -- $py $tmp $RepoId $privFlag $projWsl
