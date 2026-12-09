# AutoMinutado

Sistema de minutado automático de vídeo asistido por visión artificial e identificación de sujetos (Re-ID).

> **Categoría:** Visión Artificial · Automatización Audiovisual  
> **Stack principal:** Python 3 · Computer Vision / Re-ID · Batch  
> **Autor:** Daniel San Miguel López  
> **Portfolio:** https://danielsanmiguel.vercel.app

---

## 1. Funcionalidades principales

1. **Evolución iterativa del motor de minutado:**
   - Versiones progresivas (`minutador.py`, `minutador_v2.py`, `minutador_v3.py`) con mejoras en detección y registro temporal.
   - Descarga automatizada de modelos de re-identificación mediante `descargar_modelo_reid.py`.
2. **Operación asistida y documentación interna:**
   - Lanzadores `.bat` listos para ejecución rápida y guía explicativa en `minutador/explicacion_adri.md`.

---

## 2. Arquitectura del repositorio

```text
AutoMinutado/
├── .gitignore
├── PARA_ADRI.txt
├── ejecutar_minutador.bat
├── minutador/EJECUTAR.bat
├── minutador/descargar_modelo_reid.py
├── minutador/explicacion_adri.md
├── minutador/minutador.py
├── minutador/minutador_v2.py
└── minutador/minutador_v3.py
```

---

## 3. Puesta en marcha

```bash
# Clonar el repositorio
git clone https://github.com/Dvni9/AutoMinutado.git
cd AutoMinutado

# Ejecutar
python minutador/descargar_modelo_reid.py
python minutador/minutador_v3.py
```

---

## 4. Tecnologías utilizadas

| Capa | Tecnología | Uso |
|---|---|---|
| Lenguaje | Python 3 | Pipeline de minutado automático |
| IA / Visión | Modelos Re-ID | Seguimiento y re-identificación en vídeo |
| Automatización | Batch (.bat) | Arranque simplificado |
