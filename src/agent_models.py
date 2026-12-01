"""
agent_models.py
---------------
Estructuras de datos (moldes) utilizadas por el Agente Inteligente Híbrido
para representar sus capas, percepciones de entrada y respuestas estructuradas.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class CapaAgente(str, Enum):
    """Capas de decisión de la arquitectura híbrida del agente."""
    REACTIVA = "REACTIVA"
    DELIBERATIVA = "DELIBERATIVA"


@dataclass
class Percepcion:
    """Todo lo que el agente percibe en un turno (texto, entidades, foto y botón humano)."""
    mensaje: str = ""
    tiene_imagen: bool = False
    nombre_imagen: Optional[str] = None
    decision_humana: Optional[str] = None  # "aceptar" | "rechazar" | None
    intencion_nlp: Optional[str] = None
    entidades: Dict[str, Any] = field(default_factory=lambda: {"lote": None, "anden": None})
    diagnostico_visual: Optional[Dict[str, Any]] = None
    error_visual: Optional[str] = None


@dataclass
class AgentResponse:
    """Respuesta completa del agente que la API Flask convierte a JSON."""
    respuesta: str
    capa_activada: str
    accion_agente: str
    intencion: str
    entidades: Dict[str, Any]
    diagnostico_visual: Optional[Dict[str, Any]]
    requiere_confirmacion_humana: bool
    motivo_confirmacion: Optional[str]
    estado_sesion: Dict[str, Any]
    latencia_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "respuesta": self.respuesta,
            "capa_activada": self.capa_activada,
            "accion_agente": self.accion_agente,
            "intencion": self.intencion,
            "entidades": self.entidades,
            "diagnostico_visual": self.diagnostico_visual,
            "requiere_confirmacion_humana": self.requiere_confirmacion_humana,
            "motivo_confirmacion": self.motivo_confirmacion,
            "estado_sesion": self.estado_sesion,
            "latencia_ms": round(self.latencia_ms, 2),
        }


def normalizar_decision_humana(decision: Optional[str]) -> Optional[str]:
    """Convierte variantes de confirmación del inspector en 'aceptar' o 'rechazar'."""
    if not decision:
        return None
    d = decision.strip().lower()
    if d in ("aceptar", "aprobado", "aprobar", "intacto", "conforme", "ok"):
        return "aceptar"
    if d in ("rechazar", "rechazado", "danado", "dañado", "cuarentena", "no_conforme"):
        return "rechazar"
    return None
