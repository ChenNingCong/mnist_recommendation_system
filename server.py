from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
import io
import random
from PIL import Image, ImageDraw, ImageFont
import uvicorn
import os
from image_database import ImageDatabase
app = FastAPI(title="Image Recommendation Server")

# Mount static files directory
app.mount("/static", StaticFiles(directory="static"), name="static")


# Global image database
x = ImageDatabase()

class PreferenceSubmission(BaseModel):
    image_id: int
    liked: bool

@app.get("/get_recommend")
async def get_recommend(n_item: int = Query(default=6, ge=1, le=20)):
    """Get recommended image URLs"""
    try:
        recommended_ids = x.get_recommendations(n_item)
        urls = [f"/image/{img_id}" for img_id in recommended_ids]
        return {"recommendations": urls, "image_ids": recommended_ids}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/submit")
async def submit_preference(preference: PreferenceSubmission):
    """Submit user preference for an image"""
    try:
        x.add_preference(preference.image_id, preference.liked)
        return {"status": "success", "message": "Preference recorded"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reset")
async def reset_preference():
    """Reset user preference"""
    try:
        x.reset()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/image/{image_id}")
async def get_image(image_id: int):
    """Get image by ID"""
    try:
        pil_image = x.get_image(image_id)
        
        # Convert PIL image to bytes
        img_byte_arr = io.BytesIO()
        pil_image.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)
        
        return StreamingResponse(
            io.BytesIO(img_byte_arr.read()),
            media_type="image/png"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def get_frontend():
    """Serve the frontend HTML file"""
    return FileResponse("static/index.html")

@app.get("/index.html")
async def get_index():
    """Alternative route for index.html"""
    return FileResponse("static/index.html")

if __name__ == "__main__":
    # Create static directory if it doesn't exist
    os.makedirs("static", exist_ok=True)
    uvicorn.run(app, host="0.0.0.0", port=8000)