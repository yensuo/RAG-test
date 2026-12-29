# Asistente RAG de políticas internas

Proyecto de ejemplo que responde preguntas sobre documentos de una empresa ficticia usando recuperación semántica y Ollama.

## Requisitos

- Python 3.10 o posterior
- [Ollama](https://ollama.com/) instalado y en ejecución

## Preparación

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2
ollama pull bge-m3
```

## Uso

Desde la carpeta del proyecto:

```powershell
python rag.py
```

Escribe una pregunta sobre las políticas. Para terminar, escribe `salir`.

Los documentos de ejemplo están en `docs/` y las preguntas de prueba en `preguntas_prueba.csv`.