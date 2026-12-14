"""Small adapters over the public CScience connectors, imported only on demand."""

from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version


@dataclass(frozen=True)
class Feature:
    connector: str
    config: str
    methods: dict[str, str]


FEATURES = {
    "yoloe": Feature("YoloeConnector", "yoloe_config.YoloeConfig", {"image": "classify_batch"}),
    "clip": Feature(
        "ClipConnector", "clip_config.ClipConfig", {"image": "image_batch", "text": "text_batch"}
    ),
    "clip-spatial": Feature(
        "ClipSpatialConnector",
        "clip_spatial_config.ClipSpatialConfig",
        {"image": "image_region_batch", "text": "text_batch"},
    ),
    "ocr-tesseract": Feature("OcrTesseractConnector", "ocr_config.OcrConfig", {"image": "extract_batch"}),
    "nsfw-image": Feature("NsfwImageConnector", "nsfw_config.NsfwConfig", {"image": "classify_batch"}),
    "asr-whisper": Feature(
        "AsrWhisperConnector", "asr_config.AsrConfig", {"audio": "transcribe_audio_bytes"}
    ),
}


def installed(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def load(name: str, kind: str, overrides: dict):
    feature = FEATURES[name]
    modality = "image" if kind == "video" else kind
    if modality not in feature.methods:
        raise ValueError(f"{name} supports {', '.join(feature.methods)}, received {kind}")
    module = "cscience.features." + name.replace("-", "_")
    try:
        connector = getattr(import_module(module), feature.connector)
    except ModuleNotFoundError as error:
        raise ValueError(
            f"Cannot import {error.name}. Install the {name} extra and its dependencies."
        ) from error
    config_module, config_type = feature.config.split(".")
    config = getattr(import_module(f"{module}.{config_module}"), config_type)
    if name == "yoloe":
        overrides = {"embedding_mode": "use-embedding", **overrides}
    instance = connector(config.load_defaults(overrides=overrides))
    method = getattr(instance, feature.methods[modality])
    if modality == "audio":

        def infer(inputs):
            return {i: method(data) for i, data in enumerate(inputs)}
    else:
        infer = method
    return instance.get_feature_info(), infer


def unpack(name: str, kind: str, batch, count: int):
    """Preserve input positions and split the spatial connector's flat layout."""
    if name == "clip-spatial" and kind != "text":
        batch = {
            key: {
                "base_vector": batch.base_vectors[key],
                "regions": batch.regions,
                "vectors": [
                    batch.vectors[batch.layout.to_flat_index(i, j)] for j in range(len(batch.regions))
                ],
            }
            for i, key in enumerate(batch.item_keys)
        }
    if set(batch) != set(range(count)):
        raise ValueError("Connector output keys do not match input positions")
    return [batch[i] for i in range(count)]
