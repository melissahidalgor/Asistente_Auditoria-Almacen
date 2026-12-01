"""
api/app.py
----------
API REST en Flask para el Asistente Inteligente de Auditoría de Almacén.
Expone las 5 rutas reales que consume la interfaz web en Streamlit (app.py):
  - GET  /health
  - GET  /api/metrics
  - POST /api/inspect
  - GET  /api/sessions/<session_id>/bitacora
  - POST /api/sessions/<session_id>/reset
"""

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from flask import Flask, g, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.auditoria_manager import AuditoriaSession
from src.chatbot_engine import MLIntentClassifier
from src.intelligent_agent import HybridAuditAgent
from src.monitoring import SystemMonitor
from src.vision_classifier import VisionPackageClassifier

EXTENSIONES_IMAGEN_PERMITIDAS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_MB = 10


def _validar_archivo_imagen(file_storage: Any) -> Tuple[Optional[bytes], Optional[str], Optional[Tuple[Dict[str, Any], int]]]:
    """Valida nombre, extensión permitida y contenido de la imagen adjunta."""
    filename = (getattr(file_storage, "filename", "") or "").strip()
    if not filename:
        return None, None, ({"error": "El archivo de imagen no tiene nombre válido.", "codigo": "MISSING_FILENAME"}, 400)

    ext = Path(filename).suffix.lower()
    if ext not in EXTENSIONES_IMAGEN_PERMITIDAS:
        return None, None, (
            {"error": f"Formato no soportado ('{ext}'). Permitidos: {', '.join(sorted(EXTENSIONES_IMAGEN_PERMITIDAS))}.", "codigo": "UNSUPPORTED_MEDIA_TYPE"},
            415,
        )

    contenido = file_storage.read()
    if not contenido:
        return None, None, ({"error": "El archivo de imagen está vacío.", "codigo": "EMPTY_FILE"}, 400)
    return contenido, filename, None


def create_app(
    preload_vision: Optional[bool] = None,
    umbral_confianza: float = 0.85,
    vision_classifier: Optional[Any] = None,
    nlp_classifier: Optional[Any] = None,
    ruta_log: str = "logs/sistema_auditoria.log",
) -> Flask:
    """Fábrica de la aplicación Flask con modelos compartidos y monitoreo automático."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    CORS(app)

    if preload_vision is None:
        preload_vision = os.environ.get("PRELOAD_MODELS", "1") == "1"

    monitor = SystemMonitor(ruta_log=ruta_log)
    monitor.logger.info("Inicializando API REST Flask (preload_vision=%s, umbral=%.2f)", preload_vision, umbral_confianza)

    # Modelos compartidos (se cargan una sola vez en memoria)
    clf_nlp = nlp_classifier or MLIntentClassifier(
        model_filepath=str(ROOT_DIR / "models" / "pipeline_intenciones.joblib"),
        intents_filepath=str(ROOT_DIR / "data" / "intents.json"),
    )
    clf_vision = vision_classifier or VisionPackageClassifier(
        model_filepath=str(ROOT_DIR / "models" / "clasificador_cajas.keras"),
        metadata_filepath=str(ROOT_DIR / "models" / "metadata_vision.json"),
        lazy_load=not preload_vision,
    )

    sesiones: Dict[str, HybridAuditAgent] = {}
    sesiones_lock = threading.Lock()

    def obtener_o_crear_agente(session_id: str, responsable: str = "Inspector_Web") -> HybridAuditAgent:
        sid = (session_id or "default").strip() or "default"
        with sesiones_lock:
            if sid not in sesiones:
                sesiones[sid] = HybridAuditAgent(
                    classifier=clf_nlp,
                    vision_classifier=clf_vision,
                    session=AuditoriaSession(responsable=responsable or "Inspector_Web"),
                    ruta_bitacora=str(ROOT_DIR / "data" / f"bitacora_{sid}.json"),
                    umbral_confianza_visual=umbral_confianza,
                    monitor=monitor,
                )
            elif responsable and sesiones[sid].session.responsable != responsable:
                sesiones[sid].session.responsable = responsable
            return sesiones[sid]

    # ------------------------------------------------------------------
    # MONITOREO AUTOMÁTICO DE TODAS LAS PETICIONES (DRY)
    # ------------------------------------------------------------------
    @app.before_request
    def iniciar_cronometro():
        g.t0 = time.perf_counter()

    @app.after_request
    def registrar_peticion_http(response):
        lat_ms = (time.perf_counter() - getattr(g, "t0", time.perf_counter())) * 1000
        ruta = request.url_rule.rule if request.url_rule else request.path
        monitor.registrar_peticion(ruta, lat_ms, exito=(response.status_code < 400))
        return response

    # ------------------------------------------------------------------
    # MANEJADORES CENTRALIZADOS DE ERRORES HTTP
    # ------------------------------------------------------------------
    @app.errorhandler(RequestEntityTooLarge)
    def handle_413(_e):
        monitor.registrar_error("payload_too_large", f"Archivo excede {MAX_UPLOAD_MB} MB")
        return jsonify({"error": f"El archivo excede el máximo de {MAX_UPLOAD_MB} MB.", "codigo": "PAYLOAD_TOO_LARGE"}), 413

    @app.errorhandler(404)
    def handle_404(_e):
        return jsonify({"error": "Endpoint no encontrado.", "codigo": "NOT_FOUND"}), 404

    @app.errorhandler(405)
    def handle_405(_e):
        return jsonify({"error": "Método HTTP no permitido.", "codigo": "METHOD_NOT_ALLOWED"}), 405

    @app.errorhandler(Exception)
    def handle_500(e: Exception):
        monitor.registrar_error("internal_server_error", str(e))
        return jsonify({"error": "Error interno al procesar la solicitud.", "codigo": "INTERNAL_SERVER_ERROR"}), 500

    # ------------------------------------------------------------------
    # ENDPOINTS REST (5 rutas reales usadas por Streamlit)
    # ------------------------------------------------------------------
    @app.route("/health", methods=["GET"])
    def health():
        resumen = monitor.obtener_resumen()
        with sesiones_lock:
            num_sesiones = len(sesiones)
        return jsonify({
            "status": "ok",
            "servicio": "Asistente Inteligente de Auditoría de Almacén API",
            "version": "1.0.0",
            "modelos": {
                "nlp": "BoW + LinearSVC (SVM)",
                "vision": getattr(clf_vision, "nombre_modelo", "EfficientNetB0 (Transfer Learning)"),
                "vision_cargado_en_memoria": getattr(clf_vision, "_model", None) is not None,
                "agente": "HybridAuditAgent (Reactivo + Deliberativo)",
                "umbral_confianza_visual": umbral_confianza,
            },
            "sesiones_activas": num_sesiones,
            "uptime_segundos": resumen["uptime_segundos"],
        }), 200

    @app.route("/api/metrics", methods=["GET"])
    def metrics():
        datos = monitor.obtener_resumen()
        with sesiones_lock:
            datos["sesiones_activas"] = len(sesiones)
        return jsonify(datos), 200

    @app.route("/api/inspect", methods=["POST"])
    def api_inspect():
        imagen_bytes: Optional[bytes] = None
        nombre_imagen: Optional[str] = None

        if request.content_type and "multipart/form-data" in request.content_type:
            fuente = request.form
            if "image" in request.files and request.files["image"].filename:
                contenido, filename, err = _validar_archivo_imagen(request.files["image"])
                if err is not None:
                    body, code = err
                    monitor.registrar_error("validation_error", body["error"])
                    return jsonify(body), code
                imagen_bytes, nombre_imagen = contenido, filename
        else:
            fuente = request.get_json(silent=True)
            if not isinstance(fuente, dict):
                monitor.registrar_error("bad_request", "Payload inválido en /api/inspect")
                return jsonify({"error": "Envía multipart/form-data o JSON válido.", "codigo": "INVALID_PAYLOAD"}), 400

        session_id = str(fuente.get("session_id", "default"))
        responsable = str(fuente.get("responsable", "Inspector_Web"))
        mensaje = str(fuente.get("mensaje", "") or "")
        decision_humana = fuente.get("decision_humana")

        if not mensaje.strip() and imagen_bytes is None and not decision_humana:
            monitor.registrar_error("bad_request", "Solicitud vacía en /api/inspect")
            return jsonify({"error": "Debes enviar texto, una fotografía o una decisión humana.", "codigo": "EMPTY_INPUT"}), 400

        agente = obtener_o_crear_agente(session_id, responsable)
        resp = agente.procesar_turno(
            mensaje=mensaje,
            imagen_bytes=imagen_bytes,
            nombre_imagen=nombre_imagen,
            decision_humana=decision_humana,
        )
        data = resp.to_dict()
        data["session_id"] = session_id

        if resp.intencion == "error_imagen":
            data["error"] = resp.respuesta
            data["codigo"] = "INVALID_IMAGE"
            return jsonify(data), 422
        return jsonify(data), 200

    @app.route("/api/sessions/<session_id>/bitacora", methods=["GET"])
    def get_bitacora(session_id: str):
        agente = obtener_o_crear_agente(session_id)
        return jsonify({
            "session_id": session_id,
            "resumen": agente.obtener_estado_sesion(),
            "bitacora": list(agente.session.bitacora),
        }), 200

    @app.route("/api/sessions/<session_id>/reset", methods=["POST"])
    def reset_session(session_id: str):
        agente = obtener_o_crear_agente(session_id)
        agente.reiniciar_sesion()
        return jsonify({
            "status": "ok",
            "mensaje": f"Sesión '{session_id}' reiniciada correctamente.",
            "session_id": session_id,
            "estado_sesion": agente.obtener_estado_sesion(),
        }), 200

    return app


if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0")
    create_app(preload_vision=True).run(host=host, port=puerto, debug=False, threaded=True)
