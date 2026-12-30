"""Agente mínimo: el modelo decide si buscar en los documentos o calcular."""
import ollama
import rag

fragmentos = rag.cargar_fragmentos()
vectores = rag.embeber([f["texto"] for f in fragmentos])


def buscar_politicas(consulta: str) -> str:
    """Busca en las políticas internas de la empresa.

    Args:
        consulta: lo que se quiere saber.
    """
    return "\n".join(f["texto"] for f, _ in rag.recuperar(consulta, fragmentos, vectores))


def multiplicar(a: float, b: float) -> str:
    """Multiplica dos números.

    Args:
        a: primer número.
        b: segundo número.
    """
    return str(float(a) * float(b))


HERRAMIENTAS = {"buscar_politicas": buscar_politicas, "multiplicar": multiplicar}


def preguntar(pregunta: str, max_pasos: int = 5) -> str:
    mensajes = [
        {"role": "system", "content": "Responde en español. Usa las herramientas cuando las necesites."},
        {"role": "user", "content": pregunta},
    ]
    for _ in range(max_pasos):  # límite para evitar bucles infinitos
        msg = ollama.chat(model=rag.MODELO_LLM, messages=mensajes, tools=list(HERRAMIENTAS.values())).message
        mensajes.append(msg)
        if not msg.tool_calls:
            return msg.content
        for llamada in msg.tool_calls:
            nombre, args = llamada.function.name, llamada.function.arguments
            print(f"  -> {nombre}({args})")
            try:
                resultado = HERRAMIENTAS[nombre](**args)
            except Exception as error:
                resultado = f"Error: {error}"
            mensajes.append({"role": "tool", "tool_name": nombre, "content": resultado})
    return "No he podido completar la tarea."


if __name__ == "__main__":
    print(preguntar("¿Cuánto me pagan de internet al año?"))
