"""
test_api_flask.py
-----------------
Pruebas funcionales integradas de la API REST Flask (api/app.py) utilizando
app.test_client() para verificar las 5 rutas reales, el Agente Híbrido,
la inferencia real NLP/CNN y el manejo de errores HTTP (400, 415, 422).
"""

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.app import create_app


def ejecutar_pruebas_api() -> None:
    print("=" * 75)
    print(" PRUEBAS FUNCIONALES INTEGRADAS — API REST FLASK")
    print("=" * 75)

    app = create_app(preload_vision=True, umbral_confianza=0.85, ruta_log="logs/test_api_flask.log")
    client = app.test_client()

    # 1. GET /health
    r = client.get("/health")
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["status"] == "ok" and body["modelos"]["vision_cargado_en_memoria"] is True
    print(f"[OK] 1. GET /health -> 200 | Vision cargada: {body['modelos']['vision']}")

    # 2. POST /api/inspect (solo texto multi-turno: REACTIVA -> DELIBERATIVA)
    r = client.post("/api/inspect", json={"session_id": "s1", "mensaje": "Hola buen día"})
    assert r.status_code == 200 and r.get_json()["capa_activada"] == "REACTIVA"

    r = client.post("/api/inspect", json={"session_id": "s1", "mensaje": "Voy a auditar el lote 404 en el andén 3"})
    assert r.status_code == 200 and r.get_json()["accion_agente"] == "iniciar_auditoria"
    print("[OK] 2. POST /api/inspect (texto) -> Flujo multi-turno (REACTIVA -> DELIBERATIVA) validado")

    # 3. POST /api/inspect (multimodal con imagen real dañada -> cierre inmediato)
    img_danada = next(Path("data/dataset_img/test/damagedpackages").glob("*.jpg"))
    r = client.post(
        "/api/inspect",
        data={
            "session_id": "s1",
            "mensaje": "Adjunto foto del empaque",
            "image": (io.BytesIO(img_danada.read_bytes()), img_danada.name),
        },
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_json()
    insp = r.get_json()
    assert insp["diagnostico_visual"]["etiqueta"] == "caja_danada"
    print(f"[OK] 3. POST /api/inspect (multimodal) -> 200 | {insp['diagnostico_visual']['etiqueta']} | Capa={insp['capa_activada']} | Acción={insp['accion_agente']}")

    # 4. Contradicción multimodal -> Human-in-the-Loop -> Botón 'rechazar'
    r = client.post(
        "/api/inspect",
        data={
            "session_id": "s2",
            "mensaje": "Lote 777 andén 1, la caja viene intacta y sin golpes",
            "image": (io.BytesIO(img_danada.read_bytes()), img_danada.name),
        },
        content_type="multipart/form-data",
    )
    assert r.status_code == 200 and r.get_json()["requiere_confirmacion_humana"] is True
    assert r.get_json()["motivo_confirmacion"] == "contradiccion_multimodal"

    r_btn = client.post("/api/inspect", json={"session_id": "s2", "decision_humana": "rechazar"})
    assert r_btn.status_code == 200 and r_btn.get_json()["accion_agente"] == "cerrar_auditoria_rechazo"
    print("[OK] 4. POST /api/inspect -> Contradicción multimodal + resolución por botón 'rechazar'")

    # 5. Manejo de errores HTTP: 400 (vacío), 415 (extensión inválida), 422 (imagen corrupta)
    assert client.post("/api/inspect", json={"session_id": "s1", "mensaje": "   "}).status_code == 400
    assert client.post(
        "/api/inspect",
        data={"session_id": "s1", "image": (io.BytesIO(b"texto plano"), "documento.txt")},
        content_type="multipart/form-data",
    ).status_code == 415
    assert client.post(
        "/api/inspect",
        data={"session_id": "s1", "image": (io.BytesIO(b"bytes_corruptos"), "corrupta.jpg")},
        content_type="multipart/form-data",
    ).status_code == 422
    print("[OK] 5. Manejo de errores HTTP validado: 400 (vacío), 415 (.txt inválido), 422 (imagen corrupta)")

    # 6. Bitácora (5 columnas exactas, solo auditoría cerrada), Reset y Métricas
    r_bit = client.get("/api/sessions/s1/bitacora")
    assert r_bit.status_code == 200
    bit_s1 = r_bit.get_json()["bitacora"]
    assert len(bit_s1) == 1
    assert set(bit_s1[0].keys()) == {"fecha", "lote", "anden", "dictamen", "detalle"}
    assert bit_s1[0]["lote"] == "404" and bit_s1[0]["anden"] == 3 and bit_s1[0]["dictamen"] == "RECHAZADO_CUARENTENA"

    r_rst = client.post("/api/sessions/s1/reset")
    assert r_rst.status_code == 200 and r_rst.get_json()["estado_sesion"]["total_eventos"] == 0

    r_met = client.get("/api/metrics")
    assert r_met.status_code == 200
    met = r_met.get_json()
    assert met["peticiones_totales"] >= 9 and met["errores_totales"] >= 3
    print(
        f"[OK] 6. Bitácora (5 campos), Reset y /api/metrics validados | "
        f"Peticiones={met['peticiones_totales']} | Errores={met['errores_totales']} | "
        f"Latencia NLP={met['latencias'].get('nlp', {}).get('promedio_ms', 0)} ms | "
        f"Latencia Visión={met['latencias'].get('vision', {}).get('promedio_ms', 0)} ms"
    )

    print("\n[EXITO] TODAS LAS PRUEBAS DE LA API REST FLASK (6/6) PASARON CORRECTAMENTE.")


if __name__ == "__main__":
    ejecutar_pruebas_api()
