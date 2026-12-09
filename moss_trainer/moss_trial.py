"""Process-local experiment. No edits to the installed training libraries."""

import importlib.machinery
import os
import sys

TARGETS = {
    "kohaku": "kohakumoss.model.components.ffn",
    "sd": "library.convrot_int8_utils",
    "fizgig": "fizgig.minimax.convrot",
}


def log(msg):
    print("[MOSS Trial] " + msg, flush=True)


def patch(module, engine):
    import torch
    import moss_fast_ops as ops

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        log("Original path: requires CUDA SM89")
        return
    seen = set()
    disabled = set()

    def valid(x):
        return (
            x.is_cuda
            and x.device.index == torch.cuda.current_device()
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and 0 < x.numel() < 2**31
        )

    def note(key):
        if key not in seen:
            seen.add(key)
            log(engine + " active " + str(key))

    def fail(key, exc):
        disabled.add(key)
        log(f"{engine} fallback {key}: {exc}")

    if engine == "kohaku":
        orig = module.situ_pair

        def pair(u, g):
            if (
                not disabled
                and valid(u)
                and u.shape == g.shape
                and g.device == u.device
                and g.dtype == u.dtype
                and g.is_contiguous()
            ):
                try:
                    out = ops.Pair.apply(u, g)
                    note("SiTU")
                    return out
                except Exception as e:
                    if type(e).__module__.startswith("torch.utils.checkpoint"):
                        raise
                    fail("SiTU", e)
            return orig(u, g)

        module.situ_pair = pair
    elif engine == "sd":
        orig = module._dequantize_weight

        def unpack(wq, w_scale, groupsize, dtype, rotate_back):
            r = groupsize
            if (
                rotate_back
                and r in (16, 64, 256)
                and r not in disabled
                and dtype == torch.bfloat16
                and wq.is_cuda
                and wq.device.index == torch.cuda.current_device()
                and wq.ndim == 2
                and wq.dtype == torch.int8
                and wq.is_contiguous()
                and wq.shape[1] % r == 0
                and 0 < wq.numel() < 2**31
                and wq.numel() % 1024 == 0
                and w_scale.device == wq.device
                and w_scale.dtype == torch.float32
                and w_scale.numel() == wq.shape[0]
                and w_scale.is_contiguous()
            ):
                try:
                    out = ops.butterfly(wq, r, w_scale, dtype)
                    note(r)
                    return out
                except Exception as e:
                    if type(e).__module__.startswith("torch.utils.checkpoint"):
                        raise
                    fail(r, e)
            return orig(wq, w_scale, groupsize, dtype, rotate_back)

        module._dequantize_weight = unpack
    else:
        orig = module.rotate

        def rotate(x, rot_size):
            r = rot_size
            if (
                r == 256
                and not disabled
                and valid(x)
                and x.shape[-1] % r == 0
                and x.numel() % 1024 == 0
                and not (torch.is_grad_enabled() and x.requires_grad)
            ):
                try:
                    y = ops.butterfly(x, r)
                    note(r)
                    return y
                except Exception as e:
                    if type(e).__module__.startswith("torch.utils.checkpoint"):
                        raise
                    fail(r, e)
            return orig(x, r)

        module.rotate = rotate
    log(engine + " installed; waiting for compatible tensors")


def install(engine):
    if os.environ.get("MOSS_KERNEL_TRIAL", "1") != "1":
        return
    name = TARGETS[engine]

    def apply(module):
        try:
            patch(module, engine)
        except Exception as e:
            log(f"{engine} original path: {e}")

    if name in sys.modules:
        apply(sys.modules[name])
        return

    class Finder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
                execute = spec.loader.exec_module

                def run(module):
                    execute(module)
                    apply(module)

                spec.loader.exec_module = run
            return spec

    sys.meta_path.insert(0, Finder())
    log(engine + " armed")


if __name__ == "__main__":
    import runpy
    from pathlib import Path

    sys.argv.pop(0)
    script = Path(sys.argv[0]).resolve()
    sys.path.insert(0, str(script.parent))
    install("fizgig")
    runpy.run_path(str(script), run_name="__main__")
