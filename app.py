
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from agent.graph import build_graph
from agent.rag import add_document

app = FastAPI()

agent = build_graph()

@app.post("/chat")
async def chat(data: dict):

    result = agent.invoke({
        "question": data["question"]
    })

    return {"answer": result["answer"]}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):

    content = await file.read()
    text = content.decode()

    add_document(text)

    return {"status": "indexed"}


@app.get("/", response_class=HTMLResponse)
async def home():
    return open("ui/index.html").read()
