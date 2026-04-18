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
    return {"message": "Simple server working", "status": "ok"}

@app.get("/health")
async def health():
    return {"status": "ok", "message": "health endpoint working"}

@app.get("/test")
async def test():
    return {"test": "data", "working": True}

if __name__ == "__main__":
    print("Starting simple server on port 8010...")
    uvicorn.run(app, host="0.0.0.0", port=8010)
