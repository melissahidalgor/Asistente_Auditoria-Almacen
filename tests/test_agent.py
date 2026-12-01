"""
test_agent.py
-------------
Pruebas funcionales y unitarias del Agente Inteligente Híbrido (HybridAuditAgent),
el clasificador visual por bytes (VisionPackageClassifier.clasificar_bytes) y el
sistema de monitoreo (SystemMonitor).
"""

import sys
from pathlib import Path
from typing import Any

# Permitir ejecución directa desde la raíz del proyecto
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.auditoria_manager import AuditoriaSession
from src.chatbot_engine import MLIntentClassifier
from src.intelligent_agent import CapaAgente, HybridAuditAgent
from src.monitoring import SystemMonitor
from src.vision_classifier import VisionPackageClassifier


class MockVisionClassifier:
    """Simulador determinista para probar zona gris (<85%) y contradicción multimodal."""

    def __init__(self, etiqueta: str, confianza: float) -> None:
        self.etiqueta = etiqueta
        self.confianza = confianza

    def _resultado(self, fuente: str) -> dict[str, Any]:
        es_danada = (self.etiqueta == "caja_danada")
        return {
            "etiqueta": self.etiqueta,
            "intencion_equivalente": "reportar_dano_empaque" if es_danada else "confirmar_empaque_intacto",
            "es_danada": es_danada,
            "confianza": self.confianza,
            "probabilidad_raw": 1.0 - self.confianza if es_danada else self.confianza,
            "modelo": "MockCNN",
            "ruta_imagen": fuente
        }

    def clasificar_imagen(self, ruta_imagen: str) -> dict[str, Any]:
        return self._resultado(ruta_imagen)

    def clasificar_bytes(self, contenido: bytes, nombre_archivo: str = "mock.jpg") -> dict[str, Any]:
        return self._resultado(nombre_archivo)


def ejecutar_pruebas_agente() -> None:
    print("=" * 75)
    print(" PRUEBAS FUNCIONALES DEL AGENTE INTELIGENTE HÍBRIDO (FASE 1)")
    print("=" * 75)

    clf_nlp = MLIntentClassifier()
    monitor = SystemMonitor(ruta_log="logs/test_agent.log")

    # 1. Capa Reactiva: saludo, entrada vacía e imagen corrupta
    agente = HybridAuditAgent(
        classifier=clf_nlp,
        vision_classifier=VisionPackageClassifier(lazy_load=True),
        session=AuditoriaSession("Tester"),
        ruta_bitacora=None,
        umbral_confianza_visual=0.85,
        monitor=monitor
    )

    r_saludo = agente.procesar_turno("Hola buen día")
    assert r_saludo.capa_activada == CapaAgente.REACTIVA.value, r_saludo
    assert r_saludo.accion_agente == "respuesta_informativa", r_saludo
    print("[OK] 1. Capa Reactiva - Saludo:", r_saludo.accion_agente)

    r_vacio = agente.procesar_turno("")
    assert r_vacio.capa_activada == CapaAgente.REACTIVA.value
    assert r_vacio.accion_agente == "manejo_error"
    print("[OK] 2. Capa Reactiva - Entrada vacía interceptada:", r_vacio.accion_agente)

    r_corrupta = agente.procesar_turno("Audito lote 10 anden 1", imagen_bytes=b"no-es-una-imagen", nombre_imagen="bad.jpg")
    assert r_corrupta.capa_activada == CapaAgente.REACTIVA.value
    assert r_corrupta.accion_agente == "manejo_error"
    print("[OK] 3. Capa Reactiva - Imagen corrupta manejada sin caídas:", r_corrupta.accion_agente)

    # 2. Capa Deliberativa: Zona gris (< 85%) -> Human-in-the-Loop -> Botón RECHAZAR
    agente_gris = HybridAuditAgent(
        classifier=clf_nlp,
        vision_classifier=MockVisionClassifier("caja_danada", confianza=0.72),
        session=AuditoriaSession("Tester"),
        ruta_bitacora=None,
        umbral_confianza_visual=0.85,
        monitor=monitor
    )
    r_init = agente_gris.procesar_turno("Voy a auditar el lote 504 en el andén 2")
    assert r_init.capa_activada == CapaAgente.DELIBERATIVA.value
    assert r_init.accion_agente == "iniciar_auditoria"

    r_gris = agente_gris.procesar_turno("", imagen_bytes=b"dummy", nombre_imagen="caja_dudosa.jpg")
    assert r_gris.capa_activada == CapaAgente.DELIBERATIVA.value
    assert r_gris.requiere_confirmacion_humana is True
    assert r_gris.motivo_confirmacion == "confianza_visual_baja"
    print("[OK] 4. Capa Deliberativa - Zona gris (72% < 85%) activó Human-in-the-Loop")

    r_btn = agente_gris.procesar_turno(decision_humana="rechazar")
    assert r_btn.capa_activada == CapaAgente.DELIBERATIVA.value
    assert r_btn.requiere_confirmacion_humana is False
    assert r_btn.accion_agente == "cerrar_auditoria_rechazo"
    assert "RECHAZADO_CUARENTENA" in r_btn.respuesta
    print("[OK] 5. Capa Deliberativa - Botón UI 'rechazar' resolvió y cerró auditoría")

    # 3. Capa Deliberativa: Contradicción multimodal (Texto intacto vs Foto dañada 96%)
    agente_contra = HybridAuditAgent(
        classifier=clf_nlp,
        vision_classifier=MockVisionClassifier("caja_danada", confianza=0.96),
        session=AuditoriaSession("Tester"),
        ruta_bitacora=None,
        umbral_confianza_visual=0.85,
        monitor=monitor
    )
    r_contra = agente_contra.procesar_turno(
        mensaje="Lote 801 andén 3, la caja viene intacta sin golpes",
        imagen_bytes=b"dummy",
        nombre_imagen="caja_rota.jpg"
    )
    assert r_contra.capa_activada == CapaAgente.DELIBERATIVA.value
    assert r_contra.requiere_confirmacion_humana is True
    assert r_contra.motivo_confirmacion == "contradiccion_multimodal"
    print("[OK] 6. Capa Deliberativa - Contradicción multimodal detectada (Principio de precaución)")

    r_btn_ok = agente_contra.procesar_turno(decision_humana="aceptar")
    assert r_btn_ok.accion_agente == "cerrar_auditoria_aprobacion"
    assert "APROBADO_LIBERADO" in r_btn_ok.respuesta
    print("[OK] 7. Capa Deliberativa - Botón UI 'aceptar' resolvió contradicción y liberó lote")

    # 4. Flujo real CNN por bytes con imagen de test (alta confianza -> Capa Reactiva o Deliberativa)
    img_danada = next(Path("data/dataset_img/test/damagedpackages").glob("*.jpg"))
    agente_real = HybridAuditAgent(
        classifier=clf_nlp,
        vision_classifier=VisionPackageClassifier(lazy_load=False),
        session=AuditoriaSession("TesterReal"),
        ruta_bitacora=None,
        umbral_confianza_visual=0.85,
        monitor=monitor
    )
    r_real = agente_real.procesar_turno(
        mensaje="Audito el lote 999 en el andén 7",
        imagen_bytes=img_danada.read_bytes(),
        nombre_imagen=img_danada.name
    )
    assert r_real.diagnostico_visual is not None
    assert r_real.diagnostico_visual["etiqueta"] == "caja_danada"
    print(
        f"[OK] 8. Inferencia real CNN por bytes ({img_danada.name}): "
        f"{r_real.diagnostico_visual['etiqueta']} ({r_real.diagnostico_visual['confianza']:.1%}) "
        f"| Capa={r_real.capa_activada} | Acción={r_real.accion_agente}"
    )

    # 5. Evidencia visual obligatoria: reporte textual -> pide foto -> cruce texto/foto
    agente_pend = HybridAuditAgent(
        classifier=clf_nlp,
        vision_classifier=MockVisionClassifier("caja_intacta", confianza=0.95),
        session=AuditoriaSession("TesterPend"),
        ruta_bitacora=None,
        umbral_confianza_visual=0.85,
        requerir_evidencia_visual=True,
        monitor=monitor
    )
    r_p1 = agente_pend.procesar_turno("quiero auditar el anden 8 esta en mal estado")
    assert r_p1.accion_agente == "solicitar_slot_faltante"
    assert r_p1.estado_sesion["auditoria_abierta"] is True

    r_p2 = agente_pend.procesar_turno("lote 5")
    assert r_p2.accion_agente == "solicitar_evidencia_visual", r_p2
    assert r_p2.estado_sesion["auditoria_abierta"] is True

    # Foto contradice reporte textual previo ("mal estado" vs "caja_intacta") -> pide validación humana
    r_p3 = agente_pend.procesar_turno("", imagen_bytes=b"dummy", nombre_imagen="contradice.jpg")
    assert r_p3.requiere_confirmacion_humana is True
    assert r_p3.motivo_confirmacion == "contradiccion_multimodal"

    r_p4 = agente_pend.procesar_turno(decision_humana="rechazar")
    assert r_p4.accion_agente == "cerrar_auditoria_rechazo"
    assert r_p4.estado_sesion["auditoria_abierta"] is False
    print("[OK] 9. Capa Deliberativa - Foto obligatoria exigida + contradicción entre turnos resuelta por validación humana")

    # 6. Verificar resumen de monitoreo
    resumen_mon = monitor.obtener_resumen()
    assert resumen_mon["errores_totales"] >= 1
    assert "REACTIVA" in resumen_mon["capas_agente"]
    assert "DELIBERATIVA" in resumen_mon["capas_agente"]
    print(
        f"[OK] 10. SystemMonitor activo: capas={resumen_mon['capas_agente']}, "
        f"dictamenes={resumen_mon['dictamenes']}, errores={resumen_mon['errores_totales']}"
    )

    print("\n[EXITO] TODAS LAS PRUEBAS DEL AGENTE HÍBRIDO (10/10) PASARON CORRECTAMENTE.")


if __name__ == "__main__":
    ejecutar_pruebas_agente()
