"""
api_client.py
-------------
Cliente HTTP para comunicar la interfaz Streamlit (app.py) con la API REST
de Flask (api/app.py), manejando errores de red, timeouts y respuestas HTTP.
"""

import io
import os
from typing import Any, Dict, Optional, Tuple

import requests


def resolver_api_url(secrets: Any = None) -> str:
    """Obtiene la URL de la API Flask desde st.secrets, variable de entorno o localhost."""
    try:
        if secrets and "API_BASE_URL" in secrets and str(secrets["API_BASE_URL"]).strip():
            return str(secrets["API_BASE_URL"]).strip().rstrip("/")
    except Exception:
        pass
    return os.environ.get("API_BASE_URL", "http://127.0.0.1:5000").strip().rstrip("/")


def api_get(base_url: str, ruta: str, timeout: int = 15) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Realiza un GET seguro a la API Flask y devuelve (datos_json, mensaje_error)."""
    try:
        resp = requests.get(f"{base_url}{ruta}", timeout=timeout)
        if resp.status_code == 200:
            return resp.json(), None
        return None, _extraer_error(resp)
    except requests.exceptions.ConnectionError:
        return None, "No se pudo conectar con la API Flask. Verifica que el servidor o túnel Cloudflare esté activo."
    except requests.exceptions.Timeout:
        return None, "El servidor tardó demasiado en responder (timeout)."
    except Exception as exc:
        return None, f"Error de comunicación: {exc}"


def api_post_inspect(
    base_url: str,
    session_id: str,
    responsable: str,
    mensaje: str = "",
    imagen_bytes: Optional[bytes] = None,
    nombre_imagen: Optional[str] = None,
    decision_humana: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Envía texto, fotografía y/o decisión humana a POST /api/inspect."""
    url = f"{base_url}/api/inspect"
    datos: Dict[str, Any] = {
        "session_id": session_id,
        "responsable": responsable,
        "mensaje": mensaje,
    }
    if decision_humana:
        datos["decision_humana"] = decision_humana

    try:
        if imagen_bytes is not None:
            archivos = {"image": (nombre_imagen or "captura.jpg", io.BytesIO(imagen_bytes), "application/octet-stream")}
            resp = requests.post(url, data=datos, files=archivos, timeout=60)
        else:
            resp = requests.post(url, json=datos, timeout=20)

        body = _json_seguro(resp)
        if resp.status_code == 200:
            return body, None
        return body or None, _extraer_error(resp)
    except requests.exceptions.ConnectionError:
        return None, "Servicio de inferencia no disponible. Verifica que la API Flask y Cloudflare Tunnel estén activos."
    except requests.exceptions.Timeout:
        return None, "Tiempo de espera agotado al procesar la inspección."
    except Exception as exc:
        return None, f"Error inesperado al enviar la inspección: {exc}"


def api_post_reset(base_url: str, session_id: str) -> Optional[str]:
    """Reinicia la sesión en la API Flask. Retorna mensaje de error o None si tuvo éxito."""
    try:
        resp = requests.post(f"{base_url}/api/sessions/{session_id}/reset", timeout=15)
        return None if resp.status_code == 200 else _extraer_error(resp)
    except Exception as exc:
        return f"No se pudo reiniciar la sesión en la API: {exc}"


def _json_seguro(resp: requests.Response) -> Dict[str, Any]:
    try:
        return resp.json()
    except Exception:
        return {}


def _extraer_error(resp: requests.Response) -> str:
    body = _json_seguro(resp)
    return body.get("error") or f"El servidor respondió con error HTTP {resp.status_code}."
