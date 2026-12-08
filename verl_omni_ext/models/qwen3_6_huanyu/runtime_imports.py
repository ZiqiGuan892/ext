"""Import the Huanyu implementation provided by the Python environment."""

from importlib import import_module


def load_huanyu_native():
    native = import_module("vllm_omni.model_executor.models.minicpmo_5_0.huanyu_audio")
    required = ("HuanyuFbankFeatureExtractor", "HuanyuAudioEncoder", "huanyu_project_and_fold")
    missing = [name for name in required if not callable(getattr(native, name, None))]
    if missing:
        raise ImportError(f"{native.__name__} does not provide the required Huanyu API: {missing}")
    return native
