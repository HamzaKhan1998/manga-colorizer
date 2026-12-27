"""Download what the color lock needs, about 1.4 GB. Run once. Files already there are skipped.

    python get_lock_models.py           download
    python get_lock_models.py --list    only show what would be downloaded
"""
import shutil, subprocess, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "lock_models"
LIBS = HERE / "lock_libs"

HUGGINGFACE = "https://huggingface.co/%s/resolve/main/%s"
# the segmentation code is pinned to one version of its repository, so what runs cannot change under you
CODE = ("https://raw.githubusercontent.com/shitagaki-lab/see-through/"
        "fc4440db7c076518e313f378e28b1504e9886a95/%s")

# (where from, file name under lock_models, rough size in MB)
FILES = [
    (HUGGINGFACE % ("24yearsold/l2d_sam_iter2", "checkpoint-18000.pt"), "l2d_sam_iter2.pt", 1235),
    (HUGGINGFACE % ("deepghs/ccip_onnx", "ccip-caformer-24-randaug-pruned/model_feat.onnx"),
     "ccip_model_feat.onnx", 143),
    (HUGGINGFACE % ("deepghs/ccip_onnx", "ccip-caformer-24-randaug-pruned/model_metrics.onnx"),
     "ccip_model_metrics.onnx", 0),
    (HUGGINGFACE % ("deepghs/ccip_onnx", "ccip-caformer-24-randaug-pruned/metrics.json"), "ccip_metrics.json", 0),
    (HUGGINGFACE % ("deepghs/anime_person_detection", "person_detect_v1.3_s/model.onnx"), "person_detect.onnx", 43),
    (CODE % "LICENSE", "seethrough_code/LICENSE", 0),
]
FILES += [(CODE % ("common/modules/" + name + ".py"), "seethrough_code/modules/%s.py" % name, 0) for name in (
    "__init__", "extend_sam", "semanticsam",
    "sam/__init__", "sam/automatic_mask_generator", "sam/build_sam", "sam/predictor",
    "sam/modeling/__init__", "sam/modeling/common", "sam/modeling/image_encoder", "sam/modeling/mask_decoder",
    "sam/modeling/prompt_encoder", "sam/modeling/sam", "sam/modeling/transformer",
    "sam/utils/__init__", "sam/utils/amg", "sam/utils/transforms")]

# installed into lock_libs, so ComfyUI's own Python stays untouched
PACKAGES = ["onnxruntime==1.32.0", "protobuf", "flatbuffers"]


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "generic-client"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        shutil.copyfileobj(response, out, 1 << 20)
    if total and part.stat().st_size != total:
        sys.exit("%s came through incomplete, run this again" % target.name)
    part.replace(target)


def main():
    if "--list" in sys.argv:
        for url, name, size in FILES:
            print("%6s MB  %s" % (size or "<1", url))
        print("plus from PyPI: %s (about 17 MB)" % ", ".join(PACKAGES))
        return
    for url, name, size in FILES:
        target = MODELS / name
        if target.exists():
            continue
        print("downloading %s%s..." % (name, " (%d MB)" % size if size else ""), flush=True)
        download(url, target)
    if not (LIBS / "onnxruntime").is_dir():
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", "--only-binary=:all:",
                               "--target", str(LIBS)] + PACKAGES)
    print("the color lock is ready. Set color_lock = yes in config.ini")


if __name__ == "__main__":
    main()
