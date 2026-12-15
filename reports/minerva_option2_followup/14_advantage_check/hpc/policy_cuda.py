"""Opt-in CUDA adapter for the frozen MINERVA TinyFlow collection stack.

Call install() in each GPU worker after setting its stage search path, before
setup(). Existing CPU verification scripts do not import or install this adapter.
"""
from functools import wraps
import os
from types import MethodType

_installed = None


def _sample(self, model, cond, return_variance=False, inpaint_target=None,
            inpaint_weight=None):
    """TinyFlow temporal ensemble inference. Keep the rollout's CPU RNG stream.

    This is the fixed Euler sampler in MINERVA 64c3cc8, specialized to the
    ensemble path. Only the initial random draw uses the host generator saved
    by collect.save_snapshot and restored by branch_eval.reset_history.
    """
    import torch
    if return_variance or inpaint_target is not None or inpaint_weight is not None:
        raise RuntimeError("Expected the fixed TinyFlow temporal ensemble sampler")
    if not cond.is_cuda or cond.dtype != torch.float32:
        raise RuntimeError("TinyFlow conditions must be float32 CUDA tensors")
    cfg = self.config
    size = (cond.shape[0], cfg.horizon, self.action_dim)
    x = torch.randn(size, dtype=cond.dtype, device="cpu").to(cond.device)
    if cfg.noise_temperature != 1.0:
        x = x * cfg.noise_temperature
    steps = cfg.num_integration_steps
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((cond.shape[0],), i * dt, dtype=cond.dtype, device=cond.device)
        x = x + dt * model(x, t, cond)
    return x, None


def _adapt_recorders(encoder):
    # The frozen scripts (six, replay12, verify_gaps) attach local NumPy
    # recorders. Give only those callbacks a CPU copy. The live forward result
    # stays on CUDA and feeds the velocity model without a round trip.
    register = encoder.register_forward_hook

    @wraps(register)
    def attach(hook, *args, **kwargs):
        code = getattr(hook, "__code__", None)
        if (code is None or "numpy" not in code.co_names
                or os.path.basename(code.co_filename) not in
                {"six.py", "replay12.py", "verify_gaps.py"}):
            return register(hook, *args, **kwargs)

        def record(module, inputs, output):
            hook(module, inputs, output.detach().cpu())

        return register(record, *args, **kwargs)

    encoder.register_forward_hook = attach


def _move_history(policy, device):
    for queue in policy._queues.values():
        for i, value in enumerate(queue):
            queue[i] = value.to(device=device)
    history = policy._ensembler
    for key in ("ensembled_actions", "ensembled_actions_count"):
        value = getattr(history, key, None)
        if value is not None:
            setattr(history, key, value.to(device=device))


def install():
    """Select the local CUDA device exposed by Slurm. Fail closed on CPU."""
    global _installed
    if _installed is not None:
        return _installed
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the MINERVA GPU worker")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    # Import through the deployed PYTHONPATH. All captured Simulation and
    # restore functions subsequently look up these factories in their modules.
    import simulator
    import collect
    import branch_eval
    import restore

    make = simulator.make_policy
    processors = simulator.make_pre_post_processors
    reset_history = branch_eval.reset_history

    @wraps(make)
    def make_cuda(cfg, *args, **kwargs):
        cfg.device = str(device)
        policy = make(cfg, *args, **kwargs)
        if (cfg.type != "tinyflow" or cfg.objective != "flow"
                or policy._ensembler is None or cfg.use_amp):
            raise RuntimeError("This adapter requires the frozen FP32 TinyFlow ensemble")
        if any(p.device != device for p in policy.parameters()):
            raise RuntimeError("Policy is not entirely on the assigned GPU")
        policy.objective.sample = MethodType(torch.no_grad()(_sample), policy.objective)
        _adapt_recorders(policy.observation_encoder)
        print("MINERVA_POLICY_GPU", torch.cuda.get_device_name(device),
              "device", device, "parameters", sum(p.numel() for p in policy.parameters()),
              "noise", "cpu-generator", flush=True)
        return policy

    @wraps(processors)
    def cuda_processors(*args, **kwargs):
        defaults = dict(kwargs.get("preprocessor_overrides") or {})
        defaults["device_processor"] = dict(defaults.get("device_processor") or {},
                                             device=str(device))
        kwargs["preprocessor_overrides"] = defaults
        return processors(*args, **kwargs)

    @wraps(reset_history)
    def restore_cuda(c, *args, **kwargs):
        result = reset_history(c, *args, **kwargs)
        _move_history(c.policy, device)
        return result

    for target in (simulator, collect):
        target.make_policy = make_cuda
        target.make_pre_post_processors = cuda_processors
    branch_eval.reset_history = restore.reset_history = restore_cuda
    _installed = device
    return device
