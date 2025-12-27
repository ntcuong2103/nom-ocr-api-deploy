import base64
import numpy as np
from io import BytesIO
from PIL import Image
# Thêm # type: ignore để tắt cảnh báo import của linter
from ultralytics import YOLO # type: ignore
import litserve as ls
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import FormData, UploadFile
import torch

# --- OCR dependencies ---
from torchvision import transforms
from nom_ids_ocr.data import SeqVocab
from nom_ids_ocr.lit_trainer import LitBTTR
from config import Config
from fastapi import File, Form
from fastapi import UploadFile as FastUploadFile
# ...existing code...

class NomDetectionAPI(ls.LitAPI):
    """Han-Nom Object Detection API (YOLO)"""

    def setup(self, device):
        # Đường dẫn tới model
        model_path = "/teamspace/studios/this_studio/my-models/best.pt"
        print(f"Loading model from: {model_path}")
        
        # Load model
        self.model = YOLO(model_path) 
        
        # Chuyển model sang GPU nếu có
        if device == "cuda" and torch.cuda.is_available():
            self.model.to(device)
            
        print("✅ YOLO model loaded successfully!")

    def decode_request(self, request):
        """Nhận ảnh từ multipart hoặc JSON base64"""
        try:
            if isinstance(request, FormData):
                file = request.get("file") or request.get("image")
                if not isinstance(file, UploadFile):
                    raise ValueError("No valid UploadFile in request")
                
                # Đọc file đồng bộ
                img_bytes = file.file.read()

            elif isinstance(request, dict) and "image" in request:
                img_bytes = base64.b64decode(request["image"])

            else:
                raise ValueError(f"Unsupported request type: {type(request)}")

            return np.array(Image.open(BytesIO(img_bytes)).convert("RGB"))

        except Exception as e:
            print(f"❌ Decode error: {e}")
            return np.zeros((640, 640, 3), dtype=np.uint8)

    def predict(self, image):
        """YOLO inference"""
        try:
            results = self.model.predict(image, verbose=False)
            
            if not results or results[0].boxes is None:
                return []

            # Lấy dữ liệu boxes
            boxes_data = results[0].boxes.xyxy

            # --- SỬA LỖI TRIỆT ĐỂ BẰNG TYPE GUARD (isinstance) ---
            if isinstance(boxes_data, torch.Tensor):
                boxes = boxes_data.cpu().numpy()
            elif isinstance(boxes_data, np.ndarray):
                boxes = boxes_data
            else:
                boxes = np.array(boxes_data)
            
            print(f"✅ Detected {len(boxes)} boxes")
            return boxes
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return []

    def encode_response(self, detections): 
        """Trả về JSON: [{x, y, width, height}, ...]"""
        boxes = []
        
        if detections is None:
            return {"boxes": []}
        detections_list = detections.tolist() if isinstance(detections, np.ndarray) else detections
        if len(detections_list) == 0:
            return {"boxes": []}

        for det in detections_list:
            if len(det) >= 4:
                try:
                    x1, y1, x2, y2 = map(float, det[:4])
                    if any(map(np.isnan, [x1, y1, x2, y2])):
                        continue
                    boxes.append({
                        "x": round(x1, 2),
                        "y": round(y1, 2),
                        "width": round(max(0, x2 - x1), 2),
                        "height": round(max(0, y2 - y1), 2),
                    })
                except Exception:
                    continue
        return {"boxes": boxes}

# --- OCR helpers & state (khởi tạo một lần khi server start) ---
def _ocr_load_vocab_and_ids_dict():
    with open(Config.VOCAB_IDS, 'r', encoding='utf-8') as f:
        base_vocab = f.read().split('\n')
    ids_dict = {}
    with open(Config.IDS_EXP, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                ids_dict[parts[0]] = parts[1]
    return base_vocab, ids_dict

def _ocr_create_transforms():
    return transforms.Compose([
        transforms.Resize(size=(Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.RandomInvert(p=1.0),
        transforms.ToTensor(), 
    ])

def _ocr_load_model(checkpoint_path, vocab_size, device='cuda'):
    model = LitBTTR.load_from_checkpoint(
        checkpoint_path=str(checkpoint_path),
        map_location=device,
        d_model=256,
        growth_rate=24,
        num_layers=16,
        nhead=8,
        num_decoder_layers=3,
        dim_feedforward=1024,
        dropout=0.3,
        beam_size=Config.OCR_BEAM_SIZE,
        max_len=Config.OCR_MAX_LEN,
        alpha=Config.OCR_ALPHA,
        learning_rate=1.0,
        patience=20,
        vocab_size=vocab_size,
        SOS_IDX=1,
        EOS_IDX=2,
        PAD_IDX=0
    )
    model.eval()
    return model

def _ocr_crop_equal(image: Image.Image, bbox, expand_ratio=1.2, transform=None):
    # bbox: [x, y, width, height] theo pixel
    x, y, w_bbox, h_bbox = bbox
    w = max(w_bbox, h_bbox) * expand_ratio
    h = w
    x1 = max(0, int(x - w / 2))
    y1 = max(0, int(y - h / 2))
    x2 = min(image.width, int(x + w / 2))
    y2 = min(image.height, int(y + h / 2))
    cropped = image.crop((x1, y1, x2, y2))
    if cropped.size[0] < 1 or cropped.size[1] < 1:
        return None
    return transform(cropped) if transform else cropped

def _ocr_infer(model, image_tensor, vocab, device):
    with torch.no_grad():
        output = model.beam_search(
            image_tensor.to(device),
            beam_size=Config.OCR_BEAM_SIZE,
            max_len=Config.OCR_MAX_LEN,
            alpha=Config.OCR_ALPHA
        )
    decoded_text = vocab.decode(output)
    decoded_ids = ''.join([vocab.id2char[c] for c in output])
    return decoded_text, decoded_ids

if __name__ == "__main__":
    api = NomDetectionAPI()
    server = ls.LitServer(api, workers_per_device=2)

    app = server.app
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Khởi tạo OCR ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_vocab, ids_dict = _ocr_load_vocab_and_ids_dict()
    _vocab = SeqVocab(base_vocab, ids_dict)
    _transform = _ocr_create_transforms()
    _ocr_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    _ocr_model = _ocr_load_model(Config.OCR_CHECKPOINT, vocab_size=len(_vocab), device=_ocr_device)
    _ocr_model.to(_ocr_device)

    # Health-check: FE test bằng GET /ocr
    @app.get("/ocr")
    async def ocr_health():
        return {"status": "ok", "device": _ocr_device, "vocabSize": len(_vocab)}

    # POST multipart: image + 1 bbox (phù hợp với utils/ocr.js recognizeCharacter)
    @app.post("/ocr")
    async def ocr_post_single(
        image: FastUploadFile = File(None),
        x: float = Form(None),
        y: float = Form(None),
        width: float = Form(None),
        height: float = Form(None),
        payload: dict | None = None,  # fallback cho JSON batch
    ):
        try:
            # Case 1: multipart single bbox
            if image and x is not None and y is not None and width is not None and height is not None:
                img_bytes = await image.read()
                image_pil = Image.open(BytesIO(img_bytes)).convert("RGB")
                bbox = [float(x), float(y), float(width), float(height)]
                cropped = _ocr_crop_equal(image_pil, bbox, expand_ratio=Config.BBOX_EXPAND_RATIO, transform=_transform)
                if cropped is None:
                    return {"text": "", "ids": "", "confidence": 0, "error": "invalid_crop"}
                text, ids = _ocr_infer(_ocr_model, cropped, _vocab, _ocr_device)
                return {"text": text, "ids": ids, "confidence": 1.0}  # tạm đặt 1.0 nếu chưa có score

            # Case 2: JSON batch {image: base64, boxes: [...]}
            if isinstance(payload, dict) or (image is None and x is None and y is None):
                body = payload if isinstance(payload, dict) else {}
                image_b64 = body.get("image")
                boxes = body.get("boxes", [])
                expand_ratio = float(body.get("expandRatio", 1.2))

                if not image_b64 or not isinstance(boxes, list):
                    return {"results": [], "error": "invalid_payload"}

                image_pil = Image.open(BytesIO(base64.b64decode(image_b64))).convert("RGB")
                results = []
                for i, b in enumerate(boxes):
                    try:
                        bbox = [float(b["x"]), float(b["y"]), float(b["width"]), float(b["height"])]
                    except Exception:
                        results.append({"boxIndex": i, "text": "", "ids": "", "error": "invalid_box"})
                        continue

                    cropped = _ocr_crop_equal(image_pil, bbox, expand_ratio=expand_ratio, transform=_transform)
                    if cropped is None:
                        results.append({"boxIndex": i, "text": "", "ids": "", "error": "invalid_crop"})
                        continue

                    text, ids = _ocr_infer(_ocr_model, cropped, _vocab, _ocr_device)
                    results.append({"boxIndex": i, "text": text, "ids": ids})

                return {"results": results}

            return {"error": "unsupported_request_format"}
        except Exception as e:
            print(f"❌ OCR error: {e}")
            # Trả về format tương ứng
            if image:
                return {"text": "", "ids": "", "confidence": 0, "error": "ocr_failed"}
            return {"results": [], "error": "ocr_failed"}

    print("🚀 Starting Server on port 8000...")
    server.run(port=8000)