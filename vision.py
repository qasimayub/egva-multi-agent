"""Local CLIP routing and Qwen crop observations."""

import base64
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import Request, urlopen

from allocation import Observation

CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
QWEN_ID = "qwen3-vl:2b-instruct"


def atomic_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        try:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            Path(stream.name).replace(path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def encode_image(image, size):
    bounded = image.copy()
    bounded.thumbnail((size, size))
    output = BytesIO()
    bounded.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


class ClipRouter:
    def __init__(self, model_dir=None, device="cpu"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device
        source = str(model_dir) if model_dir is not None else CLIP_ID
        options = {"local_files_only": True} if model_dir is not None else {"revision": CLIP_REVISION}
        self.processor = CLIPProcessor.from_pretrained(source, use_fast=False, **options)
        self.model = CLIPModel.from_pretrained(source, **options).to(device).eval()
        # The notebook's center crop can drop the answer at a tile edge.
        self.processor.image_processor.do_center_crop = False
        self.processor.image_processor.size = {"height": 224, "width": 224}

    def route(self, image, crops, evidence, temperature=0.05):
        from PIL import ImageOps

        torch = self.torch
        start = perf_counter()
        with torch.inference_mode():
            tokens = self.processor(text=[f"a photo of {item}" for item in evidence],
                                    padding=True, truncation=True, return_tensors="pt").to(self.device)
            text = self.model.get_text_features(**tokens)
            text = torch.nn.functional.normalize(text.float(), dim=-1)
            image_vectors = []
            for offset in range(0, len(crops), 16):
                tiles = [image.crop(crop.box.xyxy) for crop in crops[offset:offset + 16]]
                # Preserve all pixels and the tile's aspect ratio at CLIP input.
                tiles = [ImageOps.pad(tile, (224, 224), color=(123, 117, 104)) for tile in tiles]
                pixels = self.processor(images=tiles, return_tensors="pt").to(self.device)
                vectors = self.model.get_image_features(**pixels)
                image_vectors.append(torch.nn.functional.normalize(vectors.float(), dim=-1))
            cosine = torch.cat(image_vectors) @ text.T
            relevance = (cosine / temperature).softmax(dim=0).cpu().tolist()
            raw = cosine.cpu().tolist()
        return dict(zip([crop.id for crop in crops], relevance)), raw, perf_counter() - start


class Qwen:
    def __init__(self, host, cache, model=QWEN_ID):
        self.host = host.rstrip("/")
        self.cache = cache
        self.model = model
        with urlopen(self.host + "/api/tags", timeout=10) as response:
            tags = json.load(response)["models"]
        self.digest = next((tag["digest"] for tag in tags if tag["name"] == model), None)
        if self.digest is None:
            raise RuntimeError(f"{model} must be pulled on {self.host} before running inference.")

    def ask(self, prompt, image, schema, *, image_edge, tokens):
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "format": schema,
            "keep_alive": "10m",
            "options": {"temperature": 0, "seed": 42, "num_predict": tokens, "num_ctx": 4096},
            "messages": [{"role": "user", "content": prompt, "images": [encode_image(image, image_edge)]}],
        }
        encoded = json.dumps(payload, sort_keys=True).encode()
        key = sha256(self.digest.encode() + encoded).hexdigest()
        path = self.cache / f"{key}.json" if self.cache is not None else None
        if path is not None and path.exists():
            return json.loads(path.read_text()), True
        request = Request(self.host + "/api/chat", encoded, {"Content-Type": "application/json"})
        start = perf_counter()
        with urlopen(request, timeout=150) as response:
            result = json.load(response)
        duration = perf_counter() - start
        raw = result["message"]["content"]
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        record = {
            "parsed": parsed, "raw": raw, "wall_s": duration,
            "cold_load_s": result.get("load_duration", 0) / 1e9,
            "input_tokens": result.get("prompt_eval_count"),
            "output_tokens": result.get("eval_count"),
            "finish_reason": result.get("done_reason"),
        }
        if path is not None and parsed is not None:
            atomic_json(path, record)
        return record, False

    def inspect(self, image, question, crop, *, image_edge):
        status = {"type": "string", "enum": ["present", "absent", "uncertain"]}
        coord = {"type": ["integer", "null"], "minimum": 0, "maximum": 1000}
        fields = {}
        for index in range(len(question["evidence"])):
            items = {"status": status, "x": coord, "y": coord}
            if question["kind"] == "color":
                items["value"] = {"type": "string", "enum": sorted(question["choices"]) + ["unknown"]}
            fields[f"e{index + 1}"] = object_schema(items)

        width, height = image.size
        names = "\n".join(f"e{index + 1} = {item}" for index, item in enumerate(question["evidence"]))
        prompt = (
            f"Question: {question['question']}\n"
            f"You see only tile {crop.id}, row {crop.row}, column {crop.col} (zero-based from top left). "
            f"Its full-image pixel bounds (left, top, right, bottom) are {crop.box.xyxy}; "
            f"full image width and height are {width}, {height}.\n"
            f"Look for these exact targets in the tile:\n{names}\n"
            "For each target report present if visibly identified, absent if clearly missing, "
            "or uncertain if blurry, occluded, or ambiguous. For a present target, mark its center "
            "with x and y on a scale of 0 to 1000 inside THIS TILE (top-left 0,0; bottom-right "
            "1000,1000). Use null for x and y when the center cannot be identified. "
            "If a color value is requested, give only the observed color of that exact target "
            "or unknown. Do not infer an object or color from the question alone."
        )
        record, cached = self.ask(prompt, image.crop(crop.box.xyxy), object_schema(fields),
                                  image_edge=image_edge, tokens=160)
        parsed = record["parsed"]
        observations = []
        for index in range(len(question["evidence"])):
            item = parsed.get(f"e{index + 1}") if isinstance(parsed, dict) else None
            if not isinstance(item, dict) or item.get("status") not in status["enum"]:
                observations.append(Observation("uncertain"))
                continue
            status_value, x, y = item["status"], item.get("x"), item.get("y")
            point = None
            if status_value == "present" and all(type(n) is int and 0 <= n <= 1000 for n in (x, y)):
                point = crop.box.global_point(x, y)
            value = item.get("value") if status_value == "present" else None
            value = value if value in question["choices"] else None
            observations.append(Observation(status_value, point, value))
        return observations, record, cached

    def select(self, image, question, available, history):
        from PIL import ImageDraw

        all_crops = available + [crop for crop, _ in history]
        size = max(max(crop.row, crop.col) for crop in all_crops) + 1
        ids = [crop.id for crop in available]
        checklist = " -> ".join(question["evidence"])
        if question["kind"] == "color":
            checklist += " -> verify the target's color"
        else:
            checklist += " -> compare the targets horizontally"
        past = []
        for crop, observations in history:
            statuses = []
            for observation in observations:
                description = observation.status
                if observation.point:
                    x, y = observation.point
                    description += f" at {x / image.width:.0%} from left, {y / image.height:.0%} from top"
                statuses.append(description)
            past.append(f"{crop.id}: " + ", ".join(statuses))

        overview = image.copy()
        overview.thumbnail((512, 512))
        labels = ImageDraw.Draw(overview)
        for crop in all_crops:
            x, y = crop.box.center
            point = (x * overview.width / image.width, y * overview.height / image.height)
            labels.text(point, crop.id, anchor="mm", fill="white", stroke_width=1, stroke_fill="black")
        prompt = (
            f"Question: {question['question']}\nEvidence checklist: {checklist}. "
            f"The overview labels the centers of a {size} by {size} tile grid. Codes r0c0, r0c1, etc. "
            "start at the top left, with rows increasing downward and columns to the right. "
            f"Inspections so far (statuses follow checklist order): {past}. "
            f"Choose one unvisited tile among {', '.join(ids)} where you would zoom next. "
            "Return only the tile to inspect."
        )
        schema = object_schema({"crop": {"type": "string", "enum": ids}})
        record, cached = self.ask(prompt, overview, schema, image_edge=512, tokens=24)
        parsed = record["parsed"]
        pick = parsed.get("crop") if isinstance(parsed, dict) else None
        return pick if pick in ids else None, record, cached

    def full_frame(self, image, question):
        choices = sorted(question["choices"])
        schema = object_schema({"answer": {"type": "string", "enum": choices + ["unknown"]}})
        prompt = (f"Look at this full image. {question['question']} "
                  f"Choose one of {', '.join(choices)} or unknown if the visual evidence is unclear.")
        record, cached = self.ask(prompt, image, schema, image_edge=512, tokens=32)
        parsed = record["parsed"]
        answer = parsed.get("answer") if isinstance(parsed, dict) else None
        return answer if answer in choices else None, record, cached

    def verify_zoom(self, image, point, target):
        x, y = point
        radius = round(image.width * 0.035)
        box = (max(0, round(x - radius)), max(0, round(y - radius)),
               min(image.width, round(x + radius)), min(image.height, round(y + radius)))
        schema = object_schema({
            "object": {"type": "string", "enum": [
                "umbrella", "handbag", "luggage", "person", "stroller", "vehicle", "other", "unclear",
            ]},
            "color": {"type": "string", "enum": [
                "blue", "green", "purple", "orange", "yellow", "pink",
                "red", "white", "black", "other", "unclear",
            ]},
        })
        prompt = (
            "This image is a tight zoom around a point. Identify the thing nearest the exact center. "
            "Use other if the visible center is a different kind of thing, or unclear if you cannot tell. "
            "Report the most visible color of the item at the center. For a person use their clothing color. "
            "Use unclear if you cannot identify its color."
        )
        record, cached = self.ask(prompt, image.crop(box), schema, image_edge=480, tokens=48)
        parsed = record["parsed"]
        confirmed = (
            isinstance(parsed, dict) and parsed.get("object") == target["object"]
            and (target["color"] is None or parsed.get("color") == target["color"])
        )
        return confirmed, box, record, cached
