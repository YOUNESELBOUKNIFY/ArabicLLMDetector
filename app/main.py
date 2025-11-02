import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import uvicorn

app = FastAPI(title="Détection Texte Arabe LLM")

# -------------------------------
# Servir le dossier /static
# -------------------------------
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def serve_homepage():
    try:
        with open("static/index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="index.html non trouvé")

# -------------------------------
# CORS : Autoriser les requêtes depuis n’importe où
# -------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------
# Chargement du modèle depuis Hugging Face
# -------------------------------
model_name = "younesds/detect_arabic_llm_model"

@app.on_event("startup")
def load_model():
    global tokenizer, model
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        print("✅ Modèle chargé avec succès depuis Hugging Face !")
    except Exception as e:
        print(f"❌ Erreur lors du chargement du modèle : {e}")

# -------------------------------
# Endpoint /predict pour texte
# -------------------------------
@app.post("/predict")
async def predict(request: Request):
    try:
        body = await request.json()
        if "text" not in body:
            raise HTTPException(status_code=400, detail="Champ 'text' manquant.")
        text = body["text"]

        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            pred_idx = torch.argmax(outputs.logits, dim=-1).item()

        # Conversion en nom de classe
        class_names = {0: "Humain", 1: "LLM généré"}
        prediction = class_names.get(pred_idx, "Inconnu")

        return {"text": text, "prediction": prediction}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# -------------------------------
# Lancement de l'application
# -------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
