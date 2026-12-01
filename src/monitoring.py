"""
monitoring.py
-------------
Mecanismos básicos de monitoreo, logging estructurado y telemetría en memoria
para el Asistente Inteligente de Auditoría de Almacén (Agente Híbrido + API Flask).
"""

import logging
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def configurar_logger(
    nombre: str = "auditoria_almacen",
    ruta_log: str = "logs/sistema_auditoria.log"
) -> logging.Logger:
    """Configura el logging a consola y a archivo usando logging.basicConfig."""
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    try:
        ruta = Path(ruta_log)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(ruta, encoding="utf-8"))
    except OSError:
        pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger(nombre)


class SystemMonitor:
    """
    Recolecta métricas operativas de latencia, peticiones, errores, capas del agente
    y dictámenes emitidos de forma segura para entornos concurrentes (Flask).
    """

    def __init__(self, ruta_log: str = "logs/sistema_auditoria.log") -> None:
        self._lock = threading.Lock()
        self._inicio_ts: float = time.time()
        self._inicio_iso: str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.logger = configurar_logger(ruta_log=ruta_log)

        self._peticiones_totales: int = 0
        self._peticiones_por_endpoint: Dict[str, int] = defaultdict(int)
        self._errores_totales: int = 0
        self._errores_por_tipo: Dict[str, int] = defaultdict(int)
        self._latencias_ms: Dict[str, List[float]] = defaultdict(list)
        self._capas_agente: Dict[str, int] = defaultdict(int)
        self._dictamenes: Dict[str, int] = defaultdict(int)
        self._ultimos_eventos: List[Dict[str, Any]] = []

    def registrar_peticion(self, endpoint: str, latencia_ms: float, exito: bool = True) -> None:
        with self._lock:
            self._peticiones_totales += 1
            self._peticiones_por_endpoint[endpoint] += 1
            self._latencias_ms["api"].append(latencia_ms)
            if len(self._latencias_ms["api"]) > 500:
                self._latencias_ms["api"] = self._latencias_ms["api"][-500:]
        self.logger.info(
            "API endpoint=%s exito=%s latencia_ms=%.2f",
            endpoint, exito, latencia_ms
        )

    def registrar_inferencia(self, componente: str, latencia_ms: float) -> None:
        with self._lock:
            self._latencias_ms[componente].append(latencia_ms)
            if len(self._latencias_ms[componente]) > 500:
                self._latencias_ms[componente] = self._latencias_ms[componente][-500:]

    def registrar_decision_agente(
        self,
        capa: str,
        accion: str,
        dictamen: str | None = None,
        latencia_ms: float = 0.0
    ) -> None:
        with self._lock:
            self._capas_agente[capa] += 1
            if dictamen:
                self._dictamenes[dictamen] += 1
            self._latencias_ms["agente"].append(latencia_ms)
            if len(self._latencias_ms["agente"]) > 500:
                self._latencias_ms["agente"] = self._latencias_ms["agente"][-500:]
            self._ultimos_eventos.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "capa": capa,
                "accion": accion,
                "dictamen": dictamen,
                "latencia_ms": round(latencia_ms, 2)
            })
            if len(self._ultimos_eventos) > 50:
                self._ultimos_eventos = self._ultimos_eventos[-50:]

        self.logger.info(
            "AGENTE capa=%s accion=%s dictamen=%s latencia_ms=%.2f",
            capa, accion, dictamen or "N/A", latencia_ms
        )

    def registrar_error(self, tipo_error: str, detalle: str) -> None:
        with self._lock:
            self._errores_totales += 1
            self._errores_por_tipo[tipo_error] += 1
        self.logger.error("ERROR tipo=%s detalle=%s", tipo_error, detalle)

    @staticmethod
    def _estadisticas_latencia(valores: List[float]) -> Dict[str, float]:
        if not valores:
            return {"promedio_ms": 0.0, "max_ms": 0.0, "muestras": 0}
        return {
            "promedio_ms": round(sum(valores) / len(valores), 2),
            "max_ms": round(max(valores), 2),
            "muestras": len(valores)
        }

    def obtener_resumen(self) -> Dict[str, Any]:
        with self._lock:
            tasa_error = (
                round((self._errores_totales / self._peticiones_totales) * 100, 2)
                if self._peticiones_totales > 0 else 0.0
            )
            return {
                "inicio_utc": self._inicio_iso,
                "uptime_segundos": round(time.time() - self._inicio_ts, 1),
                "peticiones_totales": self._peticiones_totales,
                "peticiones_por_endpoint": dict(self._peticiones_por_endpoint),
                "errores_totales": self._errores_totales,
                "tasa_error_pct": tasa_error,
                "errores_por_tipo": dict(self._errores_por_tipo),
                "latencias": {
                    comp: self._estadisticas_latencia(vals)
                    for comp, vals in self._latencias_ms.items()
                },
                "capas_agente": dict(self._capas_agente),
                "dictamenes": dict(self._dictamenes),
                "ultimos_eventos": list(self._ultimos_eventos[-10:])
            }
