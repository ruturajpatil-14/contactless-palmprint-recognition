"""Select and verify the PyTorch device used by local training."""

import argparse

import torch


def select_device(requested: str = "auto") -> torch.device:
    """Return a CUDA, MPS, or CPU device and reject an unavailable explicit choice."""
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        requested = next(name for name, supported in available.items() if supported)
    if not available.get(requested):
        raise ValueError(f"Device {requested!r} is unavailable. Try --device cpu.")
    return torch.device(requested)


def check_device(device: torch.device) -> None:
    """Run a tiny training step to check forward, backward and optimizer operations."""
    model = torch.nn.Conv2d(3, 4, kernel_size=3).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    images = torch.ones(2, 3, 16, 16, device=device)
    output = model(images)
    loss = output.square().mean()
    loss.backward()
    optimizer.step()
    if not all(torch.isfinite(parameter).all().item() for parameter in model.parameters()):
        raise RuntimeError("Training smoke check produced non-finite parameters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    device = select_device(args.device)
    check_device(device)
    print(f"PyTorch {torch.__version__} | {device} | convolution, backward and optimizer step passed")
