"""Use the existing Value trainer and predictors on the allocated CUDA device.

Call install() once inside each worker, before importing learner/score13.  The
original modules still own the targets, FP32 networks, CPU-portable checkpoints,
and the NumPy return values consumed by the existing ranking code.
"""
import functools
import inspect
import sys


def install(device=None):
    """Bind the Value entry points to one visible GPU; fail closed without CUDA."""
    import torch
    from advantage import value

    if not torch.cuda.is_available():
        raise RuntimeError(f"Value CUDA requested but unavailable with torch {torch.__version__}")
    dest = torch.device("cuda" if device is None else device)
    if dest.type != "cuda":
        raise ValueError(f"Expected a visible CUDA device, got {dest}")
    index = torch.cuda.current_device() if dest.index is None else dest.index
    if not 0 <= index < torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {index} is outside the allocation")
    dest = torch.device("cuda", index)
    # fit_value uses device.startswith(), so pass a string to the original code.
    target = str(dest)
    installed = getattr(value, "_vla_cuda_device", None)
    if installed is not None:
        if installed != target:
            raise RuntimeError(f"Value already installed on {installed}; requested {target}")
        return target

    torch.cuda.set_device(index)
    torch.set_float32_matmul_precision("highest")
    original_fit = value.fit_value
    original_predictor = value.ValuePredictor
    signature = inspect.signature(original_fit)

    def checked(request):
        if request is not None and torch.device(request) not in (torch.device("cuda"), dest):
            raise ValueError(f"Value is bound to {target}; conflicting device {request}")
        return target

    @functools.wraps(original_fit)
    def fit_value(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.arguments["device"] = checked(bound.arguments.get("device"))
        return original_fit(*bound.args, **bound.kwargs)

    class ValuePredictor(original_predictor):
        def __init__(self, checkpoint, device=None):
            super().__init__(checkpoint, device=checked(device))
            if any(p.device != dest for p in self.model.parameters()):
                raise RuntimeError(f"Value parameters were not loaded onto {target}")

    # Also cover the project's from-import aliases if a launcher preloaded them.
    for name in ("advantage.value", "advantage", "workflow12", "learner", "score13", "__main__"):
        module = sys.modules.get(name)
        if getattr(module, "fit_value", None) is original_fit:
            module.fit_value = fit_value
        if getattr(module, "ValuePredictor", None) is original_predictor:
            module.ValuePredictor = ValuePredictor
    value._vla_cuda_device = target
    print(f"Value training and inference: {target} ({torch.cuda.get_device_name(index)})", flush=True)
    return target
