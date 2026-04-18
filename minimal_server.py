from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

@app.get("/")
async def root():
    return {"message": "Minimal server working", "status": "ok"}

@app.get("/health")
async def health():
    return {"status": "ok", "message": "health endpoint working", "model_loaded": True, "model_params": 1100}

@app.post("/test")
async def test_endpoint(data: dict):
    print(f"Received data: {data}")
    return {"received": True, "echo": data}

if __name__ == "__main__":
    print("Starting minimal server on port 8012...")
    uvicorn.run(app, host="0.0.0.0", port=8012)
