"""
intelligent_agent.py
--------------------
Agente Inteligente Híbrido (Capa Reactiva + Capa Deliberativa) para la
Inspección Visual y Trazabilidad de Daños en Empaques en Almacén.

Ciclo del agente en cada turno (`procesar_turno`):
  1. `_percibir()`                  -> Extrae entidades, clasifica texto (NLP) y analiza foto (CNN).
  2. `_evaluar_capa_reactiva()`     -> Resuelve errores, consultas simples o fotos >=85% listas.
  3. `_evaluar_capa_deliberativa()` -> Gestiona incertidumbre (<85%), contradicción, foto obligatoria y slots.
"""

import time
from typing import Any, Dict, Optional

from src.agent_models import AgentResponse, CapaAgente, Percepcion, normalizar_decision_humana
from src.auditoria_manager import AuditoriaSession
from src.chatbot_engine import BaseIntentClassifier
from src.entity_extractor import extraer_entidades, extraer_numero_aislado
from src.monitoring import SystemMonitor
from src.vision_classifier import VisionClassifierError, VisionPackageClassifier

INTENCIONES_INSPECCION = ("reportar_dano_empaque", "confirmar_empaque_intacto")


class HybridAuditAgent:
    """Coordina NLP, Visión CNN y reglas del almacén bajo el principio Human-in-the-Loop."""

    def __init__(
        self,
        classifier: BaseIntentClassifier,
        vision_classifier: Optional[VisionPackageClassifier] = None,
        session: Optional[AuditoriaSession] = None,
        ruta_bitacora: Optional[str] = "data/bitacora_sesion.json",
        umbral_confianza_visual: float = 0.85,
        requerir_evidencia_visual: bool = True,
        monitor: Optional[SystemMonitor] = None,
    ) -> None:
        self.classifier = classifier
        self.vision_classifier = vision_classifier or VisionPackageClassifier(lazy_load=True)
        self.session = session or AuditoriaSession()
        self.ruta_bitacora = ruta_bitacora
        self.umbral_confianza_visual = umbral_confianza_visual
        self.requerir_evidencia_visual = requerir_evidencia_visual
        self.monitor = monitor

        self.esperando_confirmacion_humana: bool = False
        self.motivo_confirmacion_actual: Optional[str] = None
        self.ultimo_diagnostico_visual: Optional[Dict[str, Any]] = None

    def reiniciar_sesion(self) -> None:
        """Limpia la sesión activa y el estado deliberativo del agente."""
        self.session.reset()
        self.esperando_confirmacion_humana = False
        self.motivo_confirmacion_actual = None
        self.ultimo_diagnostico_visual = None

    # ------------------------------------------------------------------
    # 1. PERCEPCIÓN MULTIMODAL (Sensores: NLP + Entidades + Visión CNN)
    # ------------------------------------------------------------------
    def _percibir(
        self,
        mensaje: str,
        ruta_imagen: Optional[str],
        imagen_bytes: Optional[bytes],
        nombre_imagen: Optional[str],
        decision_humana: Optional[str],
    ) -> Percepcion:
        texto = (mensaje or "").strip()
        entidades = extraer_entidades(texto) if texto else {"lote": None, "anden": None}

        intencion_nlp = None
        if texto:
            t0 = time.perf_counter()
            intencion_nlp = self.classifier.clasificar(texto)
            if self.monitor:
                self.monitor.registrar_inferencia("nlp", (time.perf_counter() - t0) * 1000)

        diagnostico_visual, error_visual = None, None
        tiene_imagen = bool(imagen_bytes is not None or ruta_imagen)
        if tiene_imagen:
            t0 = time.perf_counter()
            try:
                if imagen_bytes is not None:
                    diagnostico_visual = self.vision_classifier.clasificar_bytes(imagen_bytes, nombre_imagen or "imagen.jpg")
                elif ruta_imagen:
                    diagnostico_visual = self.vision_classifier.clasificar_imagen(ruta_imagen)
                self.ultimo_diagnostico_visual = diagnostico_visual
            except (FileNotFoundError, VisionClassifierError) as exc:
                error_visual = str(exc)
                if self.monitor:
                    self.monitor.registrar_error("vision_error", error_visual)
            finally:
                if self.monitor:
                    self.monitor.registrar_inferencia("vision", (time.perf_counter() - t0) * 1000)

        return Percepcion(
            mensaje=texto,
            tiene_imagen=tiene_imagen,
            nombre_imagen=nombre_imagen or ruta_imagen,
            decision_humana=normalizar_decision_humana(decision_humana),
            intencion_nlp=intencion_nlp,
            entidades=entidades,
            diagnostico_visual=diagnostico_visual,
            error_visual=error_visual,
        )

    # ------------------------------------------------------------------
    # 2. CICLO PRINCIPAL DEL AGENTE
    # ------------------------------------------------------------------
    def procesar_turno(
        self,
        mensaje: str = "",
        ruta_imagen: Optional[str] = None,
        imagen_bytes: Optional[bytes] = None,
        nombre_imagen: Optional[str] = None,
        decision_humana: Optional[str] = None,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        p = self._percibir(mensaje, ruta_imagen, imagen_bytes, nombre_imagen, decision_humana)

        # Primero intenta resolver en Capa Reactiva; si no aplica, escala a Capa Deliberativa
        resultado = self._evaluar_capa_reactiva(p, t0) or self._evaluar_capa_deliberativa(p, t0)
        resultado.estado_sesion = self.obtener_estado_sesion()
        self._registrar_telemetria(resultado)
        return resultado

    # ------------------------------------------------------------------
    # 3. CAPA REACTIVA (Respuestas inmediatas sin planificación compleja)
    # ------------------------------------------------------------------
    def _evaluar_capa_reactiva(self, p: Percepcion, t0: float) -> Optional[AgentResponse]:
        if p.error_visual:
            return self._resp(f"[Visión IA] No fue posible analizar la imagen: {p.error_visual}", CapaAgente.REACTIVA, "manejo_error", "error_imagen", p, t0)

        if not p.mensaje and not p.tiene_imagen and not p.decision_humana:
            return self._resp("Por favor, ingresa un mensaje, adjunta una fotografía o selecciona una acción.", CapaAgente.REACTIVA, "manejo_error", "fallback", p, t0)

        if p.decision_humana or self.esperando_confirmacion_humana:
            return None  # Delega validación humana a la Capa Deliberativa

        # Caso A: Foto con alta confianza (>= 85%), sin contradicción y con lote + andén listos
        lote_ef = p.entidades.get("lote") or self.session.lote
        anden_ef = p.entidades.get("anden") if p.entidades.get("anden") is not None else self.session.anden
        if p.tiene_imagen and p.diagnostico_visual:
            vis = p.diagnostico_visual
            contradiccion, _ = self._detectar_contradiccion(p)
            if vis["confianza"] < self.umbral_confianza_visual or contradiccion or not (lote_ef and anden_ef is not None):
                return None

            self.session.actualizar_identificadores(lote=lote_ef, anden=anden_ef)
            intencion_vis = vis["intencion_equivalente"]
            es_dano = vis["es_danada"]
            lote_reg, anden_reg, _ = self._cerrar_y_guardar(
                es_danado=es_dano,
                detalle_extra=f"Imagen='{p.nombre_imagen}' -> {vis['etiqueta']} {vis['confianza']:.1%}",
            )
            prefijo = f"[Visión IA: {vis['etiqueta']} ({vis['confianza']:.1%} confianza)] [Lote {lote_reg} · andén {anden_reg}] "
            accion = "rechazo_inmediato" if es_dano else "aprobacion_inmediata"
            return self._resp(prefijo + self.classifier.obtener_respuesta_base(intencion_vis), CapaAgente.REACTIVA, accion, intencion_vis, p, t0)

        # Caso B: Consultas simples (saludo, política, despedida, fallback) sin entidades ni slots pendientes
        sin_entidades = (p.entidades.get("lote") is None and p.entidades.get("anden") is None)
        if not p.tiene_imagen and not self.session.pendiente and sin_entidades and p.intencion_nlp in ("saludo", "consultar_politica_rechazo", "despedida", "fallback"):
            intencion = p.intencion_nlp
            if intencion == "despedida":
                aviso = f" Nota: la auditoría del lote {self.session.lote} quedó abierta sin resultado." if self.session.en_progreso else ""
                self.session.cerrar_auditoria()
                self.ultimo_diagnostico_visual = None
                return self._resp(self.classifier.obtener_respuesta_base("despedida") + aviso, CapaAgente.REACTIVA, "cierre_sesion", intencion, p, t0)
            return self._resp(self.classifier.obtener_respuesta_base(intencion), CapaAgente.REACTIVA, "respuesta_informativa", intencion, p, t0)

        return None

    # ------------------------------------------------------------------
    # 4. CAPA DELIBERATIVA (Estado, Foto obligatoria y Human-in-the-Loop)
    # ------------------------------------------------------------------
    def _evaluar_capa_deliberativa(self, p: Percepcion, t0: float) -> AgentResponse:
        self.session.actualizar_identificadores(lote=p.entidades.get("lote"), anden=p.entidades.get("anden"))

        # 4.1 Resolver decisión humana explícita (botones Aceptar / Rechazar o confirmación en texto)
        if p.decision_humana:
            return self._resolver_decision_humana(p, p.decision_humana, t0)
        if self.esperando_confirmacion_humana and not p.tiene_imagen and p.intencion_nlp in INTENCIONES_INSPECCION:
            decision_txt = "rechazar" if p.intencion_nlp == "reportar_dano_empaque" else "aceptar"
            return self._resolver_decision_humana(p, decision_txt, t0)

        # 4.2 Evaluar fotografía (contradicción, zona gris < 85% o falta de lote/andén)
        if p.tiene_imagen and p.diagnostico_visual:
            vis = p.diagnostico_visual
            contradiccion, ref_texto = self._detectar_contradiccion(p)
            if contradiccion:
                return self._solicitar_confirmacion_humana(
                    p, t0, motivo="contradiccion_multimodal",
                    mensaje=(
                        f"[Revisión Humana Requerida] Detecté una contradicción entre tu reporte de texto "
                        f"('{ref_texto}') y el análisis visual ('{vis['etiqueta']}' con {vis['confianza']:.1%} de confianza). "
                        "Por principio de precaución, confirma manualmente con ACEPTAR / RECHAZAR o sube otra foto."
                    ),
                )
            if vis["confianza"] < self.umbral_confianza_visual:
                return self._solicitar_confirmacion_humana(
                    p, t0, motivo="confianza_visual_baja",
                    mensaje=(
                        f"[Revisión Humana Requerida · Visión IA: {vis['etiqueta']} ({vis['confianza']:.1%} confianza)] "
                        f"La certeza visual es menor al umbral ({self.umbral_confianza_visual:.0%}). "
                        "Confirma con los botones Aceptar / Rechazar o sube otra fotografía."
                    ),
                )
            self.esperando_confirmacion_humana = False
            self.motivo_confirmacion_actual = None
            return self._procesar_reporte_inspeccion(p, vis["intencion_equivalente"], es_visual=True, t0=t0)

        # 4.3 Resolver números aislados (slot-filling) y flujo conversacional
        intencion = self._resolver_intencion_contextual(p)
        if intencion in INTENCIONES_INSPECCION:
            return self._procesar_reporte_inspeccion(p, intencion, es_visual=False, t0=t0)
        return self._planificar_auditoria(p, intencion, t0)

    # ------------------------------------------------------------------
    # 5. SUB-RUTINAS DELIBERATIVAS
    # ------------------------------------------------------------------
    def _resolver_decision_humana(self, p: Percepcion, decision: str, t0: float) -> AgentResponse:
        self.esperando_confirmacion_humana = False
        motivo_prev = self.motivo_confirmacion_actual or "confirmacion_manual"
        self.motivo_confirmacion_actual = None

        es_dano = (decision == "rechazar")
        intencion_eq = "reportar_dano_empaque" if es_dano else "confirmar_empaque_intacto"

        if self.session.identificadores_completos:
            lote_reg, anden_reg, dictamen = self._cerrar_y_guardar(
                es_danado=es_dano,
                detalle_extra=f"Confirmación humana tras {motivo_prev}",
            )
            txt = (
                f"[Validación Humana · Lote {lote_reg} · andén {anden_reg}] Rechazo confirmado (Dictamen: {dictamen}). Segrega el paquete en zona de cuarentena."
                if es_dano else
                f"[Validación Humana · Lote {lote_reg} · andén {anden_reg}] Conformidad confirmada (Dictamen: {dictamen}). Empaque aprobado y liberado."
            )
            accion = "cerrar_auditoria_rechazo" if es_dano else "cerrar_auditoria_aprobacion"
            return self._resp(txt, CapaAgente.DELIBERATIVA, accion, intencion_eq, p, t0)

        self.session.inspeccion_pendiente = intencion_eq
        nota, slot = self._mensaje_slot_faltante()
        self.session.pendiente = slot
        etq = "RECHAZO a cuarentena" if es_dano else "APROBACIÓN de empaque"
        return self._resp(f"[Validación Humana registrada: {etq}] {nota}", CapaAgente.DELIBERATIVA, "solicitar_slot_faltante", intencion_eq, p, t0)

    def _procesar_reporte_inspeccion(self, p: Percepcion, intencion: str, es_visual: bool, t0: float) -> AgentResponse:
        es_dano = (intencion == "reportar_dano_empaque")
        base_resp = self.classifier.obtener_respuesta_base(intencion)
        vis = p.diagnostico_visual if es_visual else None
        prefijo = f"[Visión IA: {vis['etiqueta']} ({vis['confianza']:.1%} confianza)] " if vis else ""
        detalle_vis = f"Imagen='{p.nombre_imagen}' -> {vis['etiqueta']} ({vis['confianza']:.1%})" if vis else ""

        if self.session.identificadores_completos:
            if self.requerir_evidencia_visual and not es_visual:
                self.session.en_progreso = True
                self.session.inspeccion_pendiente = intencion
                self.session.pendiente = None
                return self._pedir_evidencia_visual(p, intencion, es_dano, t0)

            lote_reg, anden_reg, _ = self._cerrar_y_guardar(es_danado=es_dano, detalle_extra=detalle_vis)
            accion = "cerrar_auditoria_rechazo" if es_dano else "cerrar_auditoria_aprobacion"
            return self._resp(f"{prefijo}[Lote {lote_reg} · andén {anden_reg}] {base_resp}", CapaAgente.DELIBERATIVA, accion, intencion, p, t0)

        self.session.inspeccion_pendiente = intencion
        nota, slot = self._mensaje_slot_faltante()
        self.session.pendiente = slot
        return self._resp(f"{prefijo}{base_resp} {nota}", CapaAgente.DELIBERATIVA, "solicitar_slot_faltante", intencion, p, t0)

    def _planificar_auditoria(self, p: Percepcion, intencion: str, t0: float) -> AgentResponse:
        if self.session.lote is None:
            self.session.pendiente = "lote"
            msg = f"Andén {self.session.anden} anotado. ¿Cuál es el número de lote que vas a auditar?" if self.session.anden is not None else "Entendido. ¿Cuál es el número de lote que vas a auditar?"
            return self._resp(msg, CapaAgente.DELIBERATIVA, "solicitar_slot_faltante", intencion, p, t0)

        if self.session.anden is None:
            self.session.pendiente = "anden"
            return self._resp(f"Lote {self.session.lote} anotado. ¿En qué andén o bahía se está recibiendo?", CapaAgente.DELIBERATIVA, "solicitar_slot_faltante", intencion, p, t0)

        self.session.pendiente = None
        self.session.en_progreso = True

        # Si ya había un reporte pendiente antes de completar lote/andén
        if self.session.inspeccion_pendiente in INTENCIONES_INSPECCION:
            es_dano = (self.session.inspeccion_pendiente == "reportar_dano_empaque")
            if self.requerir_evidencia_visual and self.ultimo_diagnostico_visual is None:
                return self._pedir_evidencia_visual(p, intencion, es_dano, t0)

            lote_reg, anden_reg, dictamen = self._cerrar_y_guardar(es_danado=es_dano)
            txt = (
                f"[Lote {lote_reg} · andén {anden_reg}] Registro completado. Se asoció la alerta de daño previa (Dictamen: {dictamen}). El lote queda en cuarentena."
                if es_dano else
                f"[Lote {lote_reg} · andén {anden_reg}] Registro completado. Se asoció la confirmación previa (Dictamen: {dictamen}). Material liberado."
            )
            accion = "cerrar_auditoria_rechazo" if es_dano else "cerrar_auditoria_aprobacion"
            return self._resp(txt, CapaAgente.DELIBERATIVA, accion, intencion, p, t0)

        guia = (
            "Por favor, **adjunta obligatoriamente una fotografía del paquete** (clip 📎 o cámara) para completar la auditoría."
            if self.requerir_evidencia_visual
            else "Por favor, realiza la inspección física del paquete y describe si el empaque presenta golpes o si se encuentra intacto."
        )
        return self._resp(
            f"Entendido. He registrado el inicio de auditoría del lote {self.session.lote} en el andén {self.session.anden}. {guia}",
            CapaAgente.DELIBERATIVA, "iniciar_auditoria", intencion, p, t0,
        )

    # ------------------------------------------------------------------
    # 6. UTILIDADES INTERNAS Y ESTADO PÚBLICO
    # ------------------------------------------------------------------
    def obtener_estado_sesion(self) -> Dict[str, Any]:
        """Devuelve el estado actual de la auditoría para la API Flask y Streamlit."""
        resumen = self.session.obtener_resumen_reporte()
        auditoria_abierta = bool(
            self.session.en_progreso or self.session.lote is not None or self.session.anden is not None
            or self.session.inspeccion_pendiente is not None or self.esperando_confirmacion_humana
        )
        if self.esperando_confirmacion_humana:
            paso = "⚠️ Esperando validación humana (Aceptar / Rechazar)"
        elif not auditoria_abierta:
            paso = "⚪ Sin auditoría activa"
        elif self.session.lote is None:
            paso = "📝 Falta número de lote"
        elif self.session.anden is None:
            paso = "📝 Falta número de andén"
        elif self.requerir_evidencia_visual:
            paso = "📷 Falta evidencia fotográfica obligatoria"
        else:
            paso = "🔍 Esperando reporte de inspección (foto o texto)"

        resumen.update({
            "pendiente": self.session.pendiente,
            "inspeccion_pendiente": self.session.inspeccion_pendiente,
            "requiere_confirmacion_humana": self.esperando_confirmacion_humana,
            "imagen_cargada": self.ultimo_diagnostico_visual is not None,
            "auditoria_abierta": auditoria_abierta,
            "paso_actual": paso,
        })
        return resumen

    def _detectar_contradiccion(self, p: Percepcion) -> tuple[bool, Optional[str]]:
        if not p.diagnostico_visual:
            return False, None
        ref = p.intencion_nlp if p.intencion_nlp in INTENCIONES_INSPECCION else self.session.inspeccion_pendiente
        return (ref in INTENCIONES_INSPECCION and ref != p.diagnostico_visual["intencion_equivalente"]), ref

    def _solicitar_confirmacion_humana(self, p: Percepcion, t0: float, motivo: str, mensaje: str) -> AgentResponse:
        self.esperando_confirmacion_humana = True
        self.motivo_confirmacion_actual = motivo
        return self._resp(mensaje, CapaAgente.DELIBERATIVA, "solicitar_confirmacion_humana", "revision_humana", p, t0, hitl=True, motivo=motivo)

    def _pedir_evidencia_visual(self, p: Percepcion, intencion: str, es_dano: bool, t0: float) -> AgentResponse:
        estado_txt = "daño en el empaque" if es_dano else "empaque intacto"
        msg = (
            f"[Lote {self.session.lote} · andén {self.session.anden}] He registrado tu reporte textual de **{estado_txt}**. "
            "Para completar y cerrar la auditoría, **adjunta obligatoriamente una fotografía del empaque** (clip 📎 o cámara)."
        )
        return self._resp(msg, CapaAgente.DELIBERATIVA, "solicitar_evidencia_visual", intencion, p, t0)

    def _resolver_intencion_contextual(self, p: Percepcion) -> str:
        intencion = p.intencion_nlp or "fallback"
        sin_entidades = (p.entidades.get("lote") is None and p.entidades.get("anden") is None)
        if self.session.pendiente:
            if sin_entidades:
                num = extraer_numero_aislado(p.mensaje)
                if num is not None:
                    intencion = "iniciar_auditoria"
                    if self.session.pendiente == "lote":
                        self.session.actualizar_identificadores(lote=str(num))
                    elif self.session.pendiente == "anden":
                        self.session.actualizar_identificadores(anden=num)
            else:
                intencion = "iniciar_auditoria"
        elif intencion == "fallback" and not sin_entidades:
            intencion = "iniciar_auditoria"
        return intencion

    def _cerrar_y_guardar(self, es_danado: bool, detalle_extra: str = "") -> tuple[Optional[str], Optional[int], str]:
        """Evalúa dictamen, anota en bitácora, guarda el JSON en disco y limpia la sesión."""
        self.session.en_progreso = True
        dictamen = self.session.evaluar_empaque(es_danado=es_danado)
        lote_reg, anden_reg = self.session.lote, self.session.anden
        detalle = f"{dictamen} ({detalle_extra})" if detalle_extra else f"Lote {lote_reg} en Andén {anden_reg} -> {dictamen}"
        self.session.registrar_evento(detalle=detalle)
        if self.ruta_bitacora:
            self.session.guardar_bitacora(self.ruta_bitacora)
        self.session.cerrar_auditoria()
        self.ultimo_diagnostico_visual = None
        return lote_reg, anden_reg, dictamen

    def _mensaje_slot_faltante(self) -> tuple[str, str]:
        if self.session.lote is None and self.session.anden is not None:
            return f"He anotado el andén {self.session.anden}; por favor indícame el número de lote para asociar este registro.", "lote"
        if self.session.anden is None and self.session.lote is not None:
            return f"He anotado el lote {self.session.lote}; por favor indícame el andén para asociar este registro.", "anden"
        return "Nota: no hay una auditoría activa; indícame el lote y el andén para asociar este registro.", "lote"

    def _registrar_telemetria(self, resultado: AgentResponse) -> None:
        if not self.monitor:
            return
        dictamen = None
        if resultado.requiere_confirmacion_humana:
            dictamen = "REVISION_HUMANA"
        elif resultado.accion_agente in ("rechazo_inmediato", "cerrar_auditoria_rechazo"):
            dictamen = "RECHAZADO_CUARENTENA"
        elif resultado.accion_agente in ("aprobacion_inmediata", "cerrar_auditoria_aprobacion"):
            dictamen = "APROBADO_LIBERADO"
        self.monitor.registrar_decision_agente(resultado.capa_activada, resultado.accion_agente, dictamen, resultado.latencia_ms)

    def _resp(
        self,
        respuesta: str,
        capa: CapaAgente,
        accion: str,
        intencion: str,
        p: Percepcion,
        t0: float,
        hitl: bool = False,
        motivo: Optional[str] = None,
    ) -> AgentResponse:
        return AgentResponse(
            respuesta=respuesta,
            capa_activada=capa.value,
            accion_agente=accion,
            intencion=intencion,
            entidades=p.entidades,
            diagnostico_visual=p.diagnostico_visual,
            requiere_confirmacion_humana=hitl,
            motivo_confirmacion=motivo,
            estado_sesion=self.obtener_estado_sesion(),
            latencia_ms=(time.perf_counter() - t0) * 1000,
        )
