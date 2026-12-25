"""Private evaluation child: one CUDA context, lazy candidate models, serialized BCHW inference."""

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any


def infer(
    api: Any, name: str, model: Any, inputs: list[str], outputs: list[str], device: Any
) -> None:
    """Match restoration_entrypoint._run_loaded_candidate, including RGB conversion and byte truncation."""
    if not inputs or len(inputs) != len(outputs):
        raise ValueError("Invalid candidate batch")
    if len(inputs) == 1:
        api._run_loaded_candidate(
            name, model, Path(inputs[0]), Path(outputs[0]), device
        )
        return
    with api.torch.inference_mode():
        images = api.torch.cat(
            [api._load_image(Path(path), device) for path in inputs], dim=0
        )
        height, width = images.shape[-2:]
        if name.startswith("focal_"):
            images, _, _ = api._pad_to_multiple(images, 4)
        elif name == "mb_taylorformer_dehaze":
            images, _, _ = api._pad_to_multiple(images, 8)
        elif name != "nafnet_denoise":
            raise ValueError(f"Unsupported candidate: {name}")
        restored = model(images)
        if name.startswith("focal_"):
            restored = restored[2]
        restored = restored[:, :, :height, :width]
        if restored.shape != (len(inputs), 3, height, width):
            raise ValueError(f"Invalid candidate output shape: {restored.shape}")
        for item, path in zip(restored.split(1), outputs, strict=True):
            api._save_image(item, Path(path))


def main(entrypoint: str, tools: str, device_name: str) -> None:
    spec = importlib.util.spec_from_file_location("restoration_entrypoint", entrypoint)
    if spec is None or spec.loader is None:
        raise ImportError(entrypoint)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    root = Path(tools).resolve()
    if (root / "python_packages").is_dir():
        sys.path.insert(0, str(root / "python_packages"))
    device = api.torch.device(device_name)
    api.torch.cuda.set_device(device)
    models = {}
    api._emit(api.READY_PREFIX, dict(status="ready", models=["paired_candidates"]))
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request["request_id"]
            name = request["model"]
            repo, checkpoint = (
                (root / request["repo"]).resolve(),
                (root / request["checkpoint"]).resolve(),
            )
            key = (name, repo, checkpoint)
            if key not in models:
                # The native loaders bootstrap separate BasicSR namespaces and FocalNet branches.
                # Restore search paths and aliases after loading, retaining the model's module objects.
                prefixes = ("basicsr", "stage_d_focalnet_models")
                original = {
                    k: v
                    for k, v in sys.modules.items()
                    if k.partition(".")[0] in prefixes
                }
                paths = sys.path.copy()
                try:
                    models[key] = api._load_candidate_model(
                        name, repo, checkpoint, device
                    )
                finally:
                    sys.path[:] = paths
                    for k in list(sys.modules):
                        if k.partition(".")[0] in prefixes:
                            sys.modules.pop(k)
                    sys.modules.update(original)
            started = time.perf_counter()
            infer(api, name, models[key], request["input"], request["output"], device)
            api.torch.cuda.synchronize(device)
            response = dict(
                request_id=request_id,
                status="success",
                adapter="candidate",
                model=name,
                output_path=request["output"],
                inference_seconds=time.perf_counter() - started,
                peak_cuda_mb=api.torch.cuda.max_memory_allocated(device) / 1024**2,
                torch_version=api.torch.__version__,
            )
        except Exception as error:
            response = dict(
                request_id=request_id,
                status="failed",
                error=f"{type(error).__name__}: {error}",
            )
        api._emit(api.RESULT_PREFIX, response)


if __name__ == "__main__":
    main(*sys.argv[1:])
