"""Evalúa el asistente RAG con las preguntas de preguntas_prueba.csv."""
import csv
import re
from pathlib import Path

import rag

CSV_PREGUNTAS = Path(__file__).parent / "preguntas_prueba.csv"

# Patrón que debe aparecer en una respuesta correcta.
# Si añades preguntas al CSV, añade aquí su patrón.
PATRONES = {
    "¿Cuántos días de vacaciones tengo al año?": r"\b23\b",
    "¿Hasta cuándo puedo usar los días que me sobraron?": r"31 de marzo",
    "¿Qué día hay que ir obligatoriamente a la oficina?": r"\bmartes\b",
    "Acabo de entrar. ¿Cuántos días puedo trabajar desde casa?": r"\b(1|un) d[ií]a\b",
    "¿Me pagan algo por el internet de casa?": r"\b30\b",
    "¿Cuánto puedo gastar en un hotel?": r"\b110\b",
    "¿Puedo pagar una certificación con el presupuesto de formación?": r"\b800\b|^s[ií]\b",
    "¿Hay seguro médico privado?": r"no (lo )?(sé|sabes)|no (se )?(menciona|aparece|especifica|tengo)",
}


def main():
    fragmentos = rag.cargar_fragmentos()
    vectores = rag.embeber([f["texto"] for f in fragmentos])

    with open(CSV_PREGUNTAS, encoding="utf-8-sig", newline="") as f:
        casos = list(csv.DictReader(f))

    resultados = []
    for caso in casos:
        pregunta, documento = caso["pregunta"], caso["documento"]
        recuperados = rag.recuperar(pregunta, fragmentos, vectores)
        origenes = [frag["origen"] for frag, _ in recuperados]
        respuesta = rag.responder(pregunta, recuperados)

        # Las preguntas sin respuesta no cuentan para la recuperación.
        con_documento = documento != "ninguno"
        patron = PATRONES.get(pregunta)
        resultados.append({
            "pregunta": pregunta,
            "hit_1": origenes[0] == documento if con_documento else None,
            "hit_k": documento in origenes if con_documento else None,
            "correcta": bool(re.search(patron, respuesta.strip(), re.IGNORECASE)) if patron else None,
            "respuesta": respuesta,
        })

    for r in resultados:
        estado = {True: "OK", False: "FALLO", None: "SIN PATRÓN"}[r["correcta"]]
        print(f"[{estado}] {r['pregunta']}\n    {r['respuesta']}\n")

    for clave, nombre in [
        ("hit_1", "Documento correcto en la 1ª posición"),
        ("hit_k", f"Documento correcto en el top {rag.TOP_K}"),
        ("correcta", "Respuestas correctas"),
    ]:
        valores = [r[clave] for r in resultados if r[clave] is not None]
        if valores:
            print(f"{nombre}: {sum(valores)}/{len(valores)}")


if __name__ == "__main__":
    main()
