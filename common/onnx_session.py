"""ONNX Runtime sessions for the locally run models."""

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def onnx_session(model_path):
    """A session over `model_path` on CUDA when ONNX Runtime has it, else the CPU."""
    import onnxruntime

    if not model_path.is_file():
        raise FileNotFoundError(f"No ONNX model at {model_path}")
    # onnxruntime-gpu ships without cuDNN; load the one torch's nvidia wheels carry.
    onnxruntime.preload_dlls()
    providers = [
        provider
        for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if provider in onnxruntime.get_available_providers()
    ]
    # Errors only: the exports' unused initializers and graph rewrites warn at load, and
    # VGGT-Omega's ScatterND warns on every run through the process-wide default logger.
    onnxruntime.set_default_logger_severity(3)
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(str(model_path), options, providers=providers)
    if session.get_providers()[0] != "CUDAExecutionProvider":
        print(f"CUDA unavailable to ONNX Runtime; running {model_path.name} on the CPU")
    return session
