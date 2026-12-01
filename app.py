"""
app.py
------
Interfaz Web en Streamlit del Asistente Inteligente de Auditoría de Almacén.
Se comunica con la API REST de Flask (api/app.py) a través de src/api_client.py.
"""

import json
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from src.api_client import api_get, api_post_inspect, api_post_reset, resolver_api_url

# -----------------------------------------------------------------------------
# 1. CONFIGURACIÓN INICIAL Y ESTILOS
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Auditoría Inteligente de Almacén", page_icon="📦", layout="wide")

ruta_css = Path(__file__).resolve().parent / "assets" / "styles.css"
if ruta_css.exists():
    st.markdown(f"<style>{ruta_css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

API_URL = resolver_api_url(st.secrets)
SECCIONES = ["💬 Auditoría Multimodal", "📋 Bitácora y Trazabilidad", "📊 Monitoreo y Salud"]
MENSAJE_BIENVENIDA = (
    "¡Hola! Soy tu **Asistente Inteligente de Auditoría de Almacén**. "
    "Indícame el **lote** y el **andén** que vas a inspeccionar, adjunta una "
    "**fotografía del empaque** (📎) o usa la cámara en vivo (📷)."
)


# -----------------------------------------------------------------------------
# 2. ESTADO DE SESIÓN Y ENVÍO DE TURNOS A LA API FLASK
# -----------------------------------------------------------------------------
def inicializar_estado() -> None:
    """Crea la memoria de la sesión en Streamlit si todavía no existe."""
    defaults = {
        "session_id": f"web_{uuid.uuid4().hex[:8]}",
        "responsable": "Inspector_Anden",
        "mensajes": [{"role": "assistant", "content": MENSAJE_BIENVENIDA}],
        "ultimo_agente": None,
        "auditoria_mostrada": None,
        "requiere_confirmacion": False,
        "motivo_confirmacion": None,
        "error_banner": None,
        "vista_actual": SECCIONES[0],
        "camera_key": 0,
    }
    for clave, valor in defaults.items():
        if clave not in st.session_state:
            st.session_state[clave] = valor


def enviar_turno(
    mensaje: str = "",
    imagen_bytes: Optional[bytes] = None,
    nombre_imagen: Optional[str] = None,
    decision_humana: Optional[str] = None,
    etiqueta_usuario: Optional[str] = None,
) -> None:
    """Manda el turno a POST /api/inspect y guarda la respuesta en el historial."""
    st.session_state.error_banner = None

    # 1) Mostrar en el chat lo que envió el inspector
    msg_usr: Dict[str, Any] = {
        "role": "user",
        "content": etiqueta_usuario or mensaje or "📷 Fotografía de empaque enviada para inspección.",
    }
    if imagen_bytes is not None:
        msg_usr["image_bytes"] = imagen_bytes
        msg_usr["image_name"] = nombre_imagen or "empaque.jpg"
    st.session_state.mensajes.append(msg_usr)

    # 2) Llamar a la API Flask (NLP + Visión + Agente Híbrido)
    with st.spinner("Analizando con NLP, Visión CNN y Agente Híbrido..."):
        data, err = api_post_inspect(
            base_url=API_URL,
            session_id=st.session_state.session_id,
            responsable=st.session_state.responsable,
            mensaje=mensaje,
            imagen_bytes=imagen_bytes,
            nombre_imagen=nombre_imagen,
            decision_humana=decision_humana,
        )

    # 3) Manejar error o actualizar estado de pantalla
    if err:
        st.session_state.error_banner = err
        st.session_state.mensajes.append({"role": "assistant", "content": f"⚠️ **Error:** {err}"})
        return

    assert data is not None
    st.session_state.ultimo_agente = data
    st.session_state.requiere_confirmacion = bool(data.get("requiere_confirmacion_humana", False))
    st.session_state.motivo_confirmacion = data.get("motivo_confirmacion")
    actualizar_auditoria_mostrada(data)
    st.session_state.mensajes.append({"role": "assistant", "content": data.get("respuesta", "")})


def obtener_dictamen_ui(ultimo: Optional[Dict[str, Any]]) -> tuple[str, str, bool]:
    """Devuelve (texto_dictamen, clase_css, imagen_cargada) para la tarjeta del sidebar."""
    estado = (ultimo or {}).get("estado_sesion", {})
    accion = (ultimo or {}).get("accion_agente", "")
    insp_pend = estado.get("inspeccion_pendiente")
    diag_vis = (ultimo or {}).get("diagnostico_visual")

    if st.session_state.requiere_confirmacion:
        texto, css = "⚠️ Revisión humana", "pill-warn"
    elif accion in ("rechazo_inmediato", "cerrar_auditoria_rechazo") or insp_pend == "reportar_dano_empaque":
        texto, css = "🚫 Empaque dañado", "pill-err"
    elif accion in ("aprobacion_inmediata", "cerrar_auditoria_aprobacion") or insp_pend == "confirmar_empaque_intacto":
        texto, css = "✅ Empaque intacto", "pill-ok"
    else:
        texto, css = "⏳ Pendiente", "pill-info"

    recien_cerrada = accion in ("rechazo_inmediato", "aprobacion_inmediata", "cerrar_auditoria_rechazo", "cerrar_auditoria_aprobacion")
    imagen_cargada = bool(estado.get("imagen_cargada", False) or diag_vis is not None or recien_cerrada)
    return texto, css, imagen_cargada


def actualizar_auditoria_mostrada(data: Dict[str, Any]) -> None:
    """
    Mantiene visible en el sidebar el estado de la auditoría actual o de la última
    auditoría cerrada hasta que se inicie una nueva o se pulse Reiniciar.
    """
    estado = data.get("estado_sesion", {})
    accion = data.get("accion_agente", "")
    auditoria_abierta = bool(estado.get("auditoria_abierta", False))
    recien_cerrada = accion in (
        "rechazo_inmediato",
        "aprobacion_inmediata",
        "cerrar_auditoria_rechazo",
        "cerrar_auditoria_aprobacion",
    )

    if not auditoria_abierta and not recien_cerrada:
        return

    prev = st.session_state.auditoria_mostrada or {}
    # Si la auditoría previa ya estaba cerrada, comenzamos un registro limpio
    base_prev = {} if prev.get("cerrada") else prev

    entidades = data.get("entidades") or {}
    lote = estado.get("lote") or entidades.get("lote") or base_prev.get("lote")
    if estado.get("anden") is not None:
        anden = estado.get("anden")
    elif entidades.get("anden") is not None:
        anden = entidades.get("anden")
    else:
        anden = base_prev.get("anden")

    dict_txt, dict_css, img_ok = obtener_dictamen_ui(data)
    diag_vis = data.get("diagnostico_visual") or base_prev.get("diagnostico_visual")

    st.session_state.auditoria_mostrada = {
        "lote": lote,
        "anden": anden,
        "dictamen_txt": dict_txt,
        "dictamen_css": dict_css,
        "imagen_cargada": bool(img_ok or base_prev.get("imagen_cargada", False)),
        "diagnostico_visual": diag_vis,
        "cerrada": recien_cerrada and not auditoria_abierta,
    }


# -----------------------------------------------------------------------------
# 3. COMPONENTES VISUALES: SIDEBAR Y ENCABEZADO FIJO
# -----------------------------------------------------------------------------
def dibujar_sidebar() -> None:
    ultimo = st.session_state.ultimo_agente
    estado = (ultimo or {}).get("estado_sesion", {})
    auditoria_abierta = bool(estado.get("auditoria_abierta", False))
    mostrada = st.session_state.auditoria_mostrada or {}
    diag_vis = mostrada.get("diagnostico_visual")

    with st.sidebar:
        # Bloque 1: Estado de la Auditoría
        st.markdown("### 📋 Estado de la Auditoría")
        st.session_state.responsable = st.text_input(
            "Inspector responsable",
            value=st.session_state.responsable,
            max_chars=40,
            disabled=auditoria_abierta,
        )
        if auditoria_abierta:
            st.caption("🔒 Bloqueado durante una auditoría en curso.")
        elif mostrada.get("cerrada"):
            st.caption("✅ Última auditoría finalizada (visible hasta iniciar una nueva).")

        col_l, col_a = st.columns(2)
        col_l.metric("Lote", mostrada.get("lote") or "—")
        col_a.metric("Andén", mostrada.get("anden") if mostrada.get("anden") is not None else "—")

        dict_txt = mostrada.get("dictamen_txt", "⏳ Pendiente")
        dict_css = mostrada.get("dictamen_css", "pill-info")
        img_ok = bool(mostrada.get("imagen_cargada", False))
        img_css, img_txt = ("pill-ok", "Cierto") if img_ok else ("pill-err", "Falso")
        st.markdown(
            f'<div class="agent-card">'
            f'<b>Dictamen:</b> <span class="status-pill {dict_css}">{dict_txt}</span><br>'
            f'<b>Imagen cargada:</b> <span class="status-pill {img_css}">{img_txt}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if diag_vis:
            conf = float(diag_vis.get("confianza", 0.0))
            st.markdown("**Diagnóstico Visual (CNN)**")
            st.progress(min(max(conf, 0.0), 1.0), text=f"{diag_vis.get('etiqueta')} · {conf:.1%} confianza")

        etiqueta_btn = "🛑 Cancelar / Reiniciar auditoría" if auditoria_abierta else "🧹 Reiniciar auditoría"
        if st.button(etiqueta_btn, width="stretch"):
            st.session_state.error_banner = api_post_reset(API_URL, st.session_state.session_id)
            st.session_state.mensajes = [{"role": "assistant", "content": "Sesión reiniciada. Indica **lote** y **andén** o adjunta una **fotografía**."}]
            st.session_state.ultimo_agente = None
            st.session_state.auditoria_mostrada = None
            st.session_state.requiere_confirmacion = False
            st.session_state.motivo_confirmacion = None
            st.rerun()

        st.divider()

        # Bloque 2: Navegación entre vistas
        st.markdown("#### 📦 Control de Auditoría")
        st.session_state.vista_actual = st.radio(
            "Sección",
            options=SECCIONES,
            index=SECCIONES.index(st.session_state.vista_actual),
            label_visibility="collapsed",
        )

        st.divider()

        # Bloque 3: Salud de la API Flask (/health)
        st.markdown("#### ⚙️ Estado del Servicio IA")
        salud, _ = api_get(API_URL, "/health", timeout=6)
        latencia_txt = f"{ultimo.get('latencia_ms', 0.0):.1f} ms" if ultimo else "—"
        if salud and salud.get("status") == "ok":
            m = salud.get("modelos", {})
            st.markdown('<span class="status-pill pill-ok">● API REST Conectada</span>', unsafe_allow_html=True)
            st.caption(
                f"NLP: `{m.get('nlp', 'BoW + LinearSVC')}`  \n"
                f"Visión: `{m.get('vision', 'EfficientNetB0')}`  \n"
                f"Umbral calidad: `{int(float(m.get('umbral_confianza_visual', 0.85)) * 100)}%`  \n"
                f"Latencia turno: `{latencia_txt}`  \n"
                f"Sesión activa: `{st.session_state.session_id}`"
            )
        else:
            st.markdown('<span class="status-pill pill-err">● API No Disponible</span>', unsafe_allow_html=True)
            st.caption("Verifica que el servidor Flask y Cloudflare Tunnel estén activos.")
            if st.button("🔄 Reintentar conexión", width="stretch"):
                st.rerun()


def dibujar_encabezado() -> None:
    """Dibuja el título azul y la cinta de estado fijos arriba al hacer scroll."""
    estado = (st.session_state.ultimo_agente or {}).get("estado_sesion", {})
    cinta_html = ""
    if st.session_state.vista_actual == SECCIONES[0]:
        if estado.get("auditoria_abierta"):
            lote = estado.get("lote") or "Pendiente"
            anden = estado.get("anden") if estado.get("anden") is not None else "Pendiente"
            paso = estado.get("paso_actual", "📷 Falta evidencia fotográfica obligatoria")
            cinta_html = (
                f'<div class="audit-strip-active">'
                f'<b>🔵 AUDITORÍA EN CURSO</b> &nbsp;|&nbsp; '
                f'<b>Inspector:</b> {st.session_state.responsable} &nbsp;|&nbsp; '
                f'<b>Lote:</b> {lote} &nbsp;|&nbsp; '
                f'<b>Andén:</b> {anden} &nbsp;|&nbsp; '
                f'<b>Siguiente paso:</b> {paso}</div>'
            )
        else:
            cinta_html = (
                '<div class="audit-strip-idle">'
                '<b>⚪ Sin auditoría activa</b> — Indica un <b>lote</b> y <b>andén</b> o adjunta una <b>fotografía</b> para iniciar.'
                '</div>'
            )

    st.markdown(
        '<div class="sticky-top-header">'
        '<div class="header-banner">'
        '<h2>📦 Asistente Inteligente de Auditoría de Almacén</h2>'
        '<p>Inspección visual de empaques, trazabilidad de lotes y control de calidad</p>'
        '</div>'
        f'{cinta_html}</div>',
        unsafe_allow_html=True,
    )
    if st.session_state.error_banner:
        st.error(st.session_state.error_banner)


# -----------------------------------------------------------------------------
# 4. LAS 3 VISTAS PRINCIPALES
# -----------------------------------------------------------------------------
def vista_chat() -> None:
    # Acciones rápidas
    c1, c2, c3 = st.columns(3)
    if c1.button("📋 Iniciar auditoría", width="stretch"):
        enviar_turno(mensaje="Quiero iniciar una auditoría")
        st.rerun()
    if c2.button("📖 Criterios de rechazo", width="stretch"):
        enviar_turno(mensaje="¿Cuáles son los criterios para rechazar un empaque?")
        st.rerun()
    if c3.button("⚠️ Reportar daño", width="stretch"):
        enviar_turno(mensaje="La caja se encuentra en mal estado")
        st.rerun()

    # Historial de mensajes
    for msg in st.session_state.mensajes:
        avatar = "🧑‍🔧" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg.get("image_bytes"):
                st.image(msg["image_bytes"], caption=msg.get("image_name", "Fotografía"), width=260)
            st.markdown(msg["content"])

    # Botones Human-in-the-Loop cuando hay baja confianza (<85%) o contradicción texto/foto
    if st.session_state.requiere_confirmacion:
        motivo = (
            "Contradicción entre tu reporte de texto y la fotografía"
            if st.session_state.motivo_confirmacion == "contradiccion_multimodal"
            else "Confianza visual menor al umbral de seguridad (85%)"
        )
        st.markdown(
            f'<div class="hitl-box"><b>⚠️ Validación Humana Requerida</b><br>'
            f'<span style="font-size:0.9rem;color:#78350F;">Motivo: {motivo}. Elige tu dictamen o sube otra foto:</span></div>',
            unsafe_allow_html=True,
        )
        b_ok, b_rej = st.columns(2)
        if b_ok.button("✅ Aceptar empaque (Aprobar y liberar)", type="primary", width="stretch"):
            enviar_turno(decision_humana="aceptar", etiqueta_usuario="✅ Confirmación del inspector: ACEPTAR empaque")
            st.rerun()
        if b_rej.button("🚫 Rechazar empaque (Enviar a cuarentena)", width="stretch"):
            enviar_turno(decision_humana="rechazar", etiqueta_usuario="🚫 Confirmación del inspector: RECHAZAR a cuarentena")
            st.rerun()

    # Barra inferior: cámara (📷) + entrada de chat con clip para foto
    col_cam, col_chat = st.columns([0.65, 7.35], vertical_alignment="bottom")
    with col_cam:
        with st.popover("📷", width="stretch"):
            foto_cam = st.camera_input("Capturar empaque", key=f"cam_{st.session_state.camera_key}")
            nota_cam = st.text_input("Nota opcional (ej. Lote 700 andén 4)", key=f"nota_{st.session_state.camera_key}")
            if foto_cam and st.button("📤 Enviar foto", type="primary", width="stretch"):
                st.session_state.camera_key += 1
                enviar_turno(
                    mensaje=nota_cam,
                    imagen_bytes=foto_cam.getvalue(),
                    nombre_imagen="captura_camara.jpg",
                    etiqueta_usuario=nota_cam or "📷 Fotografía capturada desde cámara en vivo",
                )
                st.rerun()
    with col_chat:
        entrada = st.chat_input(
            "Escribe tu mensaje (ej. 'Audito lote 504 en andén 2') o adjunta una foto...",
            accept_file=True,
            file_type=["jpg", "jpeg", "png", "webp"],
        )

    if entrada:
        texto = (entrada.text or "").strip() if hasattr(entrada, "text") else str(entrada).strip()
        archivos = entrada.files if hasattr(entrada, "files") else []
        img_bytes = archivos[0].getvalue() if archivos else None
        img_name = archivos[0].name if archivos else None
        if texto or img_bytes is not None:
            enviar_turno(mensaje=texto, imagen_bytes=img_bytes, nombre_imagen=img_name)
            st.rerun()


def vista_bitacora() -> None:
    st.subheader("📋 Bitácora de Auditorías Cerradas")
    if st.button("🔄 Actualizar bitácora"):
        st.rerun()

    datos, err = api_get(API_URL, f"/api/sessions/{st.session_state.session_id}/bitacora")
    if err:
        st.error(err)
        return

    bitacora = (datos or {}).get("bitacora", [])
    resumen = (datos or {}).get("resumen", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Auditorías registradas", len(bitacora))
    k2.metric("Lote activo", resumen.get("lote") or "Ninguno")
    k3.metric("Andén activo", resumen.get("anden") if resumen.get("anden") is not None else "Ninguno")
    k4.metric("Lotes a cuarentena", sum(1 for e in bitacora if e.get("dictamen") == "RECHAZADO_CUARENTENA"))

    if not bitacora:
        st.info("Aún no hay auditorías cerradas en esta sesión.")
        return

    cols = ["fecha", "responsable", "lote", "anden", "dictamen", "detalle"]
    df = pd.DataFrame(bitacora)
    cols_ok = [c for c in cols if c in df.columns]
    st.dataframe(df[cols_ok], width="stretch", hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Descargar JSON",
        data=json.dumps(bitacora, ensure_ascii=False, indent=2),
        file_name=f"bitacora_{st.session_state.session_id}.json",
        mime="application/json",
        width="stretch",
    )
    d2.download_button(
        "⬇️ Descargar CSV",
        data=df[cols_ok].to_csv(index=False).encode("utf-8-sig"),
        file_name=f"bitacora_{st.session_state.session_id}.csv",
        mime="text/csv",
        width="stretch",
    )


def vista_monitoreo() -> None:
    st.subheader("📊 Monitoreo Operativo y Telemetría")
    if st.button("🔄 Actualizar métricas"):
        st.rerun()

    m, err = api_get(API_URL, "/api/metrics")
    if err or not m:
        st.error(err or "No se pudieron consultar las métricas.")
        return

    lat = m.get("latencias", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peticiones totales", m.get("peticiones_totales", 0))
    c2.metric("Errores", m.get("errores_totales", 0), delta=f"{m.get('tasa_error_pct', 0.0)}%", delta_color="inverse")
    c3.metric("Latencia NLP", f"{lat.get('nlp', {}).get('promedio_ms', 0.0)} ms")
    c4.metric("Latencia Visión CNN", f"{lat.get('vision', {}).get('promedio_ms', 0.0)} ms")

    izq, der = st.columns(2)
    with izq:
        st.markdown("#### Capas del Agente Híbrido")
        if m.get("capas_agente"):
            st.bar_chart(pd.DataFrame([{"Capa": k, "Decisiones": v} for k, v in m["capas_agente"].items()]).set_index("Capa"))
    with der:
        st.markdown("#### Dictámenes Emitidos")
        if m.get("dictamenes"):
            st.bar_chart(pd.DataFrame([{"Dictamen": k, "Cantidad": v} for k, v in m["dictamenes"].items()]).set_index("Dictamen"))

    if m.get("ultimos_eventos"):
        st.markdown("#### Últimas Decisiones del Agente")
        st.dataframe(pd.DataFrame(m["ultimos_eventos"]), width="stretch", hide_index=True)
    if m.get("errores_por_tipo"):
        st.markdown("#### Desglose de Errores")
        st.json(m["errores_por_tipo"])


# -----------------------------------------------------------------------------
# 5. PUNTO DE ENTRADA PRINCIPAL
# -----------------------------------------------------------------------------
inicializar_estado()
dibujar_sidebar()
dibujar_encabezado()

if st.session_state.vista_actual == SECCIONES[0]:
    vista_chat()
elif st.session_state.vista_actual == SECCIONES[1]:
    vista_bitacora()
else:
    vista_monitoreo()
