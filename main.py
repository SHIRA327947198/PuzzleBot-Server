from fastapi import FastAPI, Request
import uvicorn
import numpy as np
import cv2
# ייבוא הפונקציה מהתיקייה הפנימית
from puzzle_assembly_project.main import solve_puzzle_logic 

app = FastAPI()

@app.post("/solve")
async def solve(request: Request):
    # קבלת התמונה מה-ESP32
    body = await request.body()
    nparr = np.frombuffer(body, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return {"status": "error", "message": "No image received"}

    # הפעלת הלוגיקה של הפאזל
    result = solve_puzzle_logic(img)

    # החזרת התשובה ל-ESP32
    return {"status": "success", "instructions": result}

if __name__ == "__main__":
    import os
    # משיכת הפורט שהענן מקצה, ואם אין כזה - ברירת מחדל 8000
    port = int(os.environ.get("PORT", 8000)) 
    uvicorn.run(app, host="0.0.0.0", port=port)