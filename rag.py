from pathlib import Path

import numpy as np
import ollama

MODELO_LLM = "llama3.2"
MODELO_EMBEDDINGS = "bge-m3"
TOP_K = 3
CARPETA = Path(__file__).parent / "docs"


def cargar_fragmentos():
    """Divide cada documento en párrafos y les añade el título como contexto."""
    fragmentos = []
    for ruta in sorted(CARPETA.glob("*.txt")):
        texto = ruta.read_text(encoding="utf-8-sig")
        titulo, *parrafos = [p.strip() for p in texto.split("\n\n") if p.strip()]
        for parrafo in parrafos:
            fragmentos.append({"origen": ruta.name, "texto": f"{titulo}\n{parrafo}"})
    return fragmentos


def embeber(textos):
    """Convierte textos en vectores de longitud 1."""
    vectores = np.array(ollama.embed(model=MODELO_EMBEDDINGS, input=textos)["embeddings"])
    return vectores / np.linalg.norm(vectores, axis=1, keepdims=True)


def recuperar(pregunta, fragmentos, vectores):
    """Devuelve los fragmentos más parecidos a la pregunta (similitud coseno)."""
    similitudes = vectores @ embeber([pregunta])[0]
    mejores = np.argsort(similitudes)[::-1][:TOP_K]
    return [(fragmentos[i], similitudes[i]) for i in mejores]


def responder(pregunta, recuperados):
    contexto = "\n\n".join(f["texto"] for f, _ in recuperados)
    instrucciones = (
        "Responde en español usando solo el contexto. "
        "Si la respuesta no está en el contexto, di que no lo sabes."
    )
    respuesta = ollama.chat(
        model=MODELO_LLM,
        messages=[
            {"role": "system", "content": instrucciones},
            {"role": "user", "content": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"},
        ],
        options={"temperature": 0},
    )
    return respuesta["message"]["content"]


def main():
    fragmentos = cargar_fragmentos()
    if not fragmentos:
        raise SystemExit(f"No hay documentos .txt en {CARPETA}")
    vectores = embeber([f["texto"] for f in fragmentos])
    print(f"{len(fragmentos)} fragmentos indexados. Escribe 'salir' para terminar.")

    while True:
        pregunta = input("\nPregunta: ").strip()
        if pregunta.lower() == "salir":
            break
        if not pregunta:
            continue
        recuperados = recuperar(pregunta, fragmentos, vectores)
        print("\n" + responder(pregunta, recuperados))
        print("\nFragmentos usados:")
        for fragmento, similitud in recuperados:
            print(f"  {similitud:.2f}  {fragmento['origen']}")


if __name__ == "__main__":
    main()
