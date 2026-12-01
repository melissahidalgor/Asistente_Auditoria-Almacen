# 📦 Asistente Inteligente de Auditoría de Almacén

Aplicación web inteligente integral para la **Inspección Visual y Trazabilidad de Daños en Empaques durante la Recepción de Mercancías**, combinando:
- **NLP (`BoW + LinearSVC`):** Clasificación de 7 intenciones operativas (`92.9% ± 2.5%` en 5-Fold Stratified CV) y extracción de entidades (`lote`, `andén`).
- **Visión por Computadora (`EfficientNetB0` Transfer Learning):** Clasificación binaria `caja_danada` vs. `caja_intacta` (`95.1%` Accuracy/Precision/Recall/F1 en conjunto Test).
- **Agente Inteligente Híbrido (`src/intelligent_agent.py`):** Capa **Reactiva** (errores, consultas rápidas y dictámenes de alta confianza $\ge 85\%$) + Capa **Deliberativa** (zona gris `50%–85%` con *Human-in-the-Loop*, principio de precaución ante contradicción texto/foto y planificación de trazabilidad).
- **API REST (`api/app.py`):** Servidor Flask con 5 endpoints (`/health`, `/api/metrics`, `/api/inspect`, `/api/sessions/<id>/bitacora`, `/api/sessions/<id>/reset`), manejo centralizado de errores HTTP y monitoreo en tiempo real (`src/monitoring.py`).
- **Interfaz Web (`app.py`):** Aplicación en Streamlit con chat multimodal, carga de imagen/cámara en vivo, botones contextuales **Aceptar / Rechazar**, bitácora exportable y panel de telemetría.

---

## Instalación (entorno local completo)

```bash
pip install -r requirements-local.txt
```
*(El archivo `requirements.txt` contiene únicamente las dependencias ligeras que utiliza **Streamlit Community Cloud**).*

---

## Ejecución Local (Flask + Streamlit)

### 1. Iniciar la API REST (Terminal 1)
```bash
python api/app.py
```
La API precargará los modelos (`BoW + LinearSVC` y `EfficientNetB0`) y quedará escuchando en `http://127.0.0.1:5000`.
- Salud del servicio: `http://127.0.0.1:5000/health`
- Métricas en vivo: `http://127.0.0.1:5000/api/metrics`

### 2. Iniciar la Interfaz Web en Streamlit (Terminal 2)
```bash
python -m streamlit run app.py
```

---

## Despliegue en la Nube (GitHub + Cloudflare Tunnel + Streamlit Community Cloud)

1. **Publicar la API Flask con Cloudflare Tunnel:**
   ```bash
   cloudflared tunnel --url http://localhost:5000
   ```
   Copia la URL pública HTTPS generada (ej. `https://xxxx-xxxx.trycloudflare.com`).
2. **Desplegar en Streamlit Community Cloud:**
   - Conecta el repositorio de GitHub y selecciona `app.py` como archivo principal.
   - En **Settings → Secrets**, agrega:
     ```toml
     API_BASE_URL = "https://xxxx-xxxx.trycloudflare.com"
     ```
   - Guarda y reinicia la aplicación; el semáforo de la barra lateral cambiará a **● API REST Conectada**.

---

## Pruebas Automatizadas

```bash
# Pruebas funcionales del Agente Inteligente Híbrido (10 escenarios)
python tests/test_agent.py

# Pruebas funcionales integradas de la API REST Flask (7 escenarios + errores HTTP)
python tests/test_api_flask.py

# Batería de 10 conversaciones oficiales (43 turnos)
python tests/run_tests.py --modo ml

# Chat interactivo por consola (pruebas rápidas)
python chat_interactivo.py --modo ml
```
