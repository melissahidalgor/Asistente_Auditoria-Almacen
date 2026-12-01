"""
dialogue_manager.py
-------------------
Adaptador ligero del gestor de diálogo multimodal del Asistente de Auditoría de Almacén.
Delega la lógica de percepción, slot-filling, inspección visual y políticas de calidad
al Agente Inteligente Híbrido (HybridAuditAgent), manteniendo una única fuente de verdad
y 100% de compatibilidad con la consola interactiva, pruebas oficiales y notebooks.

USADO PARA AVANCE 1 Y 2, NO APLICA EN DESPLIEGUE FINAL. 
"""

from typing import Any, Dict, Optional

from src.auditoria_manager import AuditoriaSession
from src.chatbot_engine import BaseIntentClassifier
from src.intelligent_agent import HybridAuditAgent
from src.vision_classifier import VisionPackageClassifier


class DialogueManager:
    """
    Interfaz simplificada sobre HybridAuditAgent que recibe texto y/o ruta de imagen
    y retorna directamente la respuesta textual para el inspector.
    """

    def __init__(
        self,
        classifier: BaseIntentClassifier,
        session: Optional[AuditoriaSession] = None,
        ruta_bitacora: Optional[str] = "data/bitacora_sesion.json",
        vision_classifier: Optional[VisionPackageClassifier] = None,
        umbral_confianza_visual: float = 0.85,
        requerir_evidencia_visual: bool = False
    ) -> None:
        self.agent: HybridAuditAgent = HybridAuditAgent(
            classifier=classifier,
            vision_classifier=vision_classifier,
            session=session,
            ruta_bitacora=ruta_bitacora,
            umbral_confianza_visual=umbral_confianza_visual,
            requerir_evidencia_visual=requerir_evidencia_visual
        )
        self.classifier: BaseIntentClassifier = self.agent.classifier
        self.session: AuditoriaSession = self.agent.session
        self.ruta_bitacora: Optional[str] = self.agent.ruta_bitacora
        self.vision_classifier: VisionPackageClassifier = self.agent.vision_classifier
        self.ultima_intencion: str = "fallback"
        self.ultimo_resultado_visual: Optional[Dict[str, Any]] = None

    def responder(self, mensaje: str = "", ruta_imagen: Optional[str] = None) -> str:
        """Ejecuta un turno conversacional o multimodal delegando en HybridAuditAgent."""
        resultado = self.agent.procesar_turno(mensaje=mensaje, ruta_imagen=ruta_imagen)
        self.ultima_intencion = resultado.intencion
        if resultado.diagnostico_visual is not None:
            self.ultimo_resultado_visual = resultado.diagnostico_visual
        return resultado.respuesta
