from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Forecast API Running"}

@app.get("/health")
def health():
    return {"status": "ok"}