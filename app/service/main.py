from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from app.core.decision import DecisionEngine
from app.core.explain import Explain
from app.models.toxicity import ToxicityModel
from app.models.sentiment import SentimentModel
from app.models.rewrite import RewriteModel

app = FastAPI(title="AI Rewiew Moderator")

engine = DecisionEngine(
    toxicity_model=ToxicityModel(),
    sentiment_model=SentimentModel(),
    rewrite_model=RewriteModel(),
    explainer=Explain()
)

@app.get("/")
def index():
    return FileResponse("app/service/frontend/index.html")

class Comment(BaseModel):
    text: str

@app.post("/moderate")
def moderate(comment: Comment):
    try:
        return engine.moderate(comment.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))