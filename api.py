from fastapi import FastAPI
from pydantic import BaseModel
from evaluations import evaluar_prompt  # Importas tu lógica

app = FastAPI()

class PromptRequest(BaseModel):
    prompt: str

@app.post("/consulta")
def procesar_prompt(request: PromptRequest):
    prompt = request.prompt
    print(f"Prompt recibido desde API: {prompt}")
    resultado = evaluar_prompt(prompt)  # Llamas tu modelo
    return {"prompt": prompt, "resultado": resultado}
