"""API REST del asistente RAG. Arrancar con: uvicorn api:app --reload"""
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

import rag

app = FastAPI(title="Asistente RAG")


class Consulta(BaseModel):
    pregunta: str = Field(min_length=3)


@lru_cache
def indice():
    fragmentos = rag.cargar_fragmentos()
    return fragmentos, rag.embeber([f["texto"] for f in fragmentos])


@app.post("/preguntar")
def preguntar(consulta: Consulta):
    fragmentos, vectores = indice()
    recuperados = rag.recuperar(consulta.pregunta, fragmentos, vectores)
    return {
        "respuesta": rag.responder(consulta.pregunta, recuperados),
        "fuentes": sorted({f["origen"] for f, _ in recuperados}),
    }
