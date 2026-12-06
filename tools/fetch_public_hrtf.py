"""Download the fixed public HRTF used by the continuous estimator, with integrity check."""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = "https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa"
SHA256 = "e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true", help="下载改进模型使用的大耳廓 KEMAR 数据")
    args = parser.parse_args()
    name = "mit_kemar_large_pinna.sofa" if args.large else "mit_kemar_normal_pinna.sofa"
    url = "https://sofacoustics.org/data/database/mit/" + name
    expected_hash = "93a6f4e1a21fb2f16162fbe49508c35e5ddbcc60acfe7e3c4aa2847364d066d7" if args.large else SHA256
    folder = ROOT / "data/hrtf"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if target.exists():
        data = target.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError("公开 HRTF 校验不一致，请核对数据来源；没有覆盖现有文件")
    if not target.exists():
        target.write_bytes(data)
    target.with_suffix(".source.json").write_text(json.dumps({
        "source_url": url, "sha256": expected_hash, "bytes": len(data),
        "citation": "Gardner, W. G., and Martin, K. D. (1995). HRTF measurements of a KEMAR. JASA 97, 3907–3908.",
        "license": "No usage restrictions; citation requested by the dataset authors.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
