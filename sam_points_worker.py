"""Small adapter to the installed segment_anything API, executed in its local venv."""

import hashlib
import json
import socket
import sys
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(request_path):
    # This adapter never needs a network connection or a model hub.
    def no_network(*args, **kwargs):
        raise RuntimeError("SAM worker is local-only; network disabled")
    socket.socket.connect = no_network
    socket.create_connection = no_network
    import numpy as np
    import torch
    from PIL import Image
    from segment_anything import SamPredictor, sam_model_registry

    path = Path(request_path)
    request = json.loads(path.read_text(encoding="utf-8"))
    if request["device"] != "cpu" or request["model_type"] != "vit_b":
        raise ValueError("Only the local CPU ViT-B adapter is supported")
    if sha256(request["parent_path"]) != request["parent_sha256"]:
        raise ValueError("SAM parent SHA256 mismatch")
    checkpoint = Path(request["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError("Local checkpoint required; no downloads")
    torch.set_num_threads(4)
    model = sam_model_registry["vit_b"]()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device="cpu")
    predictor = SamPredictor(model)
    with Image.open(request["parent_path"]) as image:
        image.load()
        rgb = np.array(image.convert("RGB"))
    points = request["positive_points"] + request["negative_points"]
    labels = [1] * len(request["positive_points"]) + [0] * len(request["negative_points"])
    with torch.inference_mode():
        predictor.set_image(rgb, image_format="RGB")
        masks, scores, _ = predictor.predict(point_coords=np.asarray(points, dtype=np.float32),
                                             point_labels=np.asarray(labels, dtype=np.int32),
                                             multimask_output=False, return_logits=False)
    if masks.shape != (1, rgb.shape[0], rgb.shape[1]):
        raise ValueError("Unexpected SAM mask geometry")
    output = path.parent / "sam_mask.png"
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing SAM result")
    Image.fromarray(masks[0].astype(np.uint8) * 255).save(output)
    response = {
        "request_sha256": sha256(path), "mask_sha256": sha256(output),
        "checkpoint_sha256": sha256(checkpoint), "checkpoint_size": checkpoint.stat().st_size,
        "predicted_iou": float(scores[0]), "multimask_output": False,
        "model_mask_threshold": float(model.mask_threshold),
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "semantic_validation": "NOT_APPROVED", "postprocessing": "none",
    }
    (path.parent / "sam_response.json").write_text(json.dumps(response, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
