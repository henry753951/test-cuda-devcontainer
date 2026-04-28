from __future__ import annotations

import platform
import sys

import torch


def format_bytes(num_bytes: int) -> str:
    gib = num_bytes / (1024**3)
    return f"{gib:.2f} GiB"


def main() -> int:
    print("== Environment ==")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("No CUDA GPU detected by PyTorch.")
        return 1

    device_count = torch.cuda.device_count()
    print(f"GPU count: {device_count}")

    for index in range(device_count):
        props = torch.cuda.get_device_properties(index)
        total_memory = format_bytes(props.total_memory)
        capability = f"{props.major}.{props.minor}"

        print(f"\n== GPU {index} ==")
        print(f"Name: {props.name}")
        print(f"Compute capability: {capability}")
        print(f"Total memory: {total_memory}")
        print(f"Multi-processors: {props.multi_processor_count}")

    device = torch.device("cuda:0")
    a = torch.randn((1024, 1024), device=device)
    b = torch.randn((1024, 1024), device=device)
    c = a @ b
    torch.cuda.synchronize()

    print("\n== Runtime check ==")
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Current device name: {torch.cuda.get_device_name(device)}")
    print(f"Tensor device: {c.device}")
    print(f"Tensor dtype: {c.dtype}")
    print(f"Tensor mean: {c.mean().item():.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
