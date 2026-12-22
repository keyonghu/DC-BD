"""Download the official AudioSet-pretrained AST checkpoint (audioset_10_10_0.4593.pth).

Official links from https://github.com/YuanGongND/ast:
- Dropbox: https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1
- Tencent Weiyun (mirror): https://share.weiyun.com/xRGK6zmg
"""
import os
import sys

URLS = [
    "https://www.dropbox.com/s/ca0b1v2nlxzyeb4/audioset_10_10_0.4593.pth?dl=1",
]


def main():
    target = os.path.join("weights", "audioset_10_10_0.4593.pth")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target):
        print(f"[INFO] Checkpoint already exists: {target}")
        return

    try:
        import wget
    except ImportError:
        print("[ERROR] Missing package 'wget'. Install it with: pip install wget")
        sys.exit(1)

    for url in URLS:
        try:
            print(f"[INFO] Downloading AST weights from: {url}")
            wget.download(url, out=target)
            print(f"\n[INFO] Saved checkpoint to: {target}")
            return
        except Exception as exc:
            print(f"\n[WARN] Download failed: {exc}")

    print(
        "[ERROR] Automatic download failed. Please download manually and place the file at "
        "weights/audioset_10_10_0.4593.pth"
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
