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

resolvers = {}   # mode -> {scale: SuperResolver}, filled at startup


@asynccontextmanager
async def lifespan(app):
    for mode, by_scale in config.CHECKPOINTS.items():
        for scale, path in by_scale.items():
            if not path.exists():
                logger.info("No checkpoint for %s x%d (%s), skipping", mode, scale, path)
                continue
            resolver = SuperResolver(path)
            if resolver.scale != scale:
                logger.warning("%s is a x%d model, expected x%d: skipping", path, resolver.scale, scale)
                continue
            resolvers.setdefault(mode, {})[scale] = resolver
            logger.info("Loaded %s x%d model on %s", mode, scale, resolver.device)
    if not resolvers:
        logger.warning("No checkpoints found. Put best.pth in checkpoints/srnet_x2/")
    yield
    resolvers.clear()


app = FastAPI(title="Image Super-Resolution API", lifespan=lifespan)


def _first_resolver():
    for by_scale in resolvers.values():
        for resolver in by_scale.values():
            return resolver
    return None


@app.get("/api/health")
def health():
    first = _first_resolver()
    available = {mode: sorted(by_scale) for mode, by_scale in resolvers.items()}
    return {
        "status": "ok",
        "available": available,
        "available_scales": sorted({s for scales in available.values() for s in scales}),
        "device": first.device.type if first else None,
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
def enhance(file: UploadFile = File(...), scale: int = Form(2), mode: str = Form("standard")):
    if not resolvers:
        raise HTTPException(503, "No model is loaded on the server.")
    if mode not in resolvers:
        raise HTTPException(400, f"Mode '{mode}' is not available. Available modes: {sorted(resolvers)}.")
    if scale not in resolvers[mode]:
        raise HTTPException(
            400, f"x{scale} is not available in {mode} mode. Available scales: {sorted(resolvers[mode])}.")
    resolver = resolvers[mode][scale]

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
        result = resolver.enhance(img, tile=config.TILE)
        elapsed = time.perf_counter() - start

        buffer = io.BytesIO()
        result.save(buffer, format="PNG", compress_level=3)
    except Exception:
        logger.exception("Enhancement failed")
        raise HTTPException(500, "Enhancement failed on the server.")

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "scale": scale,
        "mode": mode,
        "original": {"width": width, "height": height},
        "enhanced": {"width": result.width, "height": result.height},
        "processing_time_s": round(elapsed, 2),
        "device": resolver.device.type,
        "enhanced_image": f"data:image/png;base64,{encoded}",
    }


# Mounted last so the /api routes above take priority.
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
