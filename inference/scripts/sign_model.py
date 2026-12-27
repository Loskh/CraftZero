"""Create the signed CraftZero update manifest for a versioned Safetensors file."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--key", type=Path, default=Path.home() / ".config/craftzero/model-signing.pem")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,96}\.safetensors", args.weights.name):
        parser.error("Expected a versioned model filename")
    data = args.weights.read_bytes()
    if not 0 < len(data) <= 64 * 1024 * 1024 or not 44 <= args.version <= 2147483647:
        parser.error("Invalid model size or version")
    header = json.loads(data[8:8 + int.from_bytes(data[:8], 'little')])
    metadata = header["__metadata__"]
    if (metadata["schema"], metadata["encoder"], metadata["input_dim"], metadata["num_actions"],
        metadata["value_mode"]) != ("cz-v4.1", "C", "131", "38", "decomposed"):
        parser.error("Incompatible model")
    manifest = dict(version=args.version, filename=args.weights.name, size=len(data),
                    sha256=hashlib.sha256(data).hexdigest(), schema=metadata["schema"],
                    encoder=metadata["encoder"], input_dim=int(metadata["input_dim"]),
                    num_actions=int(metadata["num_actions"]), rules_version=metadata["rules_version"],
                    min_abi_version=1)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", manifest["rules_version"]):
        parser.error("Invalid rules version")
    message = "CraftZero model v1\n" + "".join(f"{v}\n" for v in manifest.values())
    signed = subprocess.run(["openssl", "dgst", "-sha256", "-sign", str(args.key)],
                            input=message.encode("ascii"), stdout=subprocess.PIPE, check=True)
    manifest["signature"] = base64.b64encode(signed.stdout).decode("ascii")
    args.output.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
