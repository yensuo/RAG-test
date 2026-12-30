from fastapi.testclient import TestClient

import api

client = TestClient(api.app)


def test_preguntar(monkeypatch):
    # Se simula el modelo para que los tests no necesiten Ollama.
    fragmento = {"origen": "vacaciones.txt", "texto": "23 días"}
    monkeypatch.setattr(api, "indice", lambda: ([fragmento], None))
    monkeypatch.setattr(api.rag, "recuperar", lambda *a: [(fragmento, 0.9)])
    monkeypatch.setattr(api.rag, "responder", lambda *a: "23 días")

    r = client.post("/preguntar", json={"pregunta": "¿Vacaciones?"})

    assert r.status_code == 200
    assert r.json() == {"respuesta": "23 días", "fuentes": ["vacaciones.txt"]}


def test_pregunta_vacia():
    assert client.post("/preguntar", json={"pregunta": ""}).status_code == 422
