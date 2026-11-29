import base64
import io
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from src.api import config
from src.inference.predictor import SuperResolver

logger = logging.getLogger("sr-api")
logging.basicConfig(level=logging.INFO)

resolvers = {}   # scale -> SuperResolver, filled at startup


@asynccontextmanager
async def lifespan(app):
    for scale, path in config.CHECKPOINTS.items():
        if not path.exists():
            logger.info("No checkpoint for x%d (%s), skipping", scale, path)
            continue
        resolver = SuperResolver(path)
        if resolver.scale != scale:
            logger.warning("%s is a x%d model, expected x%d: skipping", path, resolver.scale, scale)
            continue
        resolvers[scale] = resolver
        logger.info("Loaded x%d model on %s", scale, resolver.device)
    if not resolvers:
        logger.warning("No checkpoints found. Put best.pth in checkpoints/srnet_x2/")
    yield
    resolvers.clear()


app = FastAPI(title="Image Super-Resolution API", lifespan=lifespan)


@app.get("/api/health")
def health():
    device = next(iter(resolvers.values())).device.type if resolvers else None
    return {
        "status": "ok",
        "available_scales": sorted(resolvers),
        "device": device,
        "max_input_side": config.MAX_INPUT_SIDE,
        "max_upload_mb": config.MAX_UPLOAD_BYTES // (1024 * 1024),
    }


def _read_image(upload):
    data = upload.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File too large (max {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Could not read this file as an image. Use PNG, JPEG, WEBP or BMP.")
    if img.format not in config.ALLOWED_FORMATS:
        raise HTTPException(400, f"Unsupported image format '{img.format}'. Use PNG, JPEG, WEBP or BMP.")
    # Apply the phone-camera rotation flag, then drop transparency/palette.
    return ImageOps.exif_transpose(img).convert("RGB")


# Plain `def` (not async): FastAPI runs it in a worker thread, so the heavy
# neural-network computation does not freeze the server for other requests.
@app.post("/api/enhance")
def enhance(file: UploadFile = File(...), scale: int = Form(2)):
    if scale not in resolvers:
        available = sorted(resolvers)
        if not available:
            raise HTTPException(503, "No model is loaded on the server.")
        raise HTTPException(400, f"x{scale} is not available. Available scales: {available}.")

    img = _read_image(file)
    width, height = img.size
    if max(width, height) > config.MAX_INPUT_SIDE:
        raise HTTPException(
            400,
            f"Image is {width}x{height}. The longest side must be at most "
            f"{config.MAX_INPUT_SIDE}px for this demo. Please resize it first.",
        )

    try:
        start = time.perf_counter()
        result = resolvers[scale].enhance(img, tile=config.TILE)
        elapsed = time.perf_counter() - start

        buffer = io.BytesIO()
        result.save(buffer, format="PNG", compress_level=3)
    except Exception:
        logger.exception("Enhancement failed")
        raise HTTPException(500, "Enhancement failed on the server.")

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "scale": scale,
        "original": {"width": width, "height": height},
        "enhanced": {"width": result.width, "height": result.height},
        "processing_time_s": round(elapsed, 2),
        "device": resolvers[scale].device.type,
        "enhanced_image": f"data:image/png;base64,{encoded}",
    }


# Mounted last so the /api routes above take priority.
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
