"""
Minutador v2.1 - Person Re-Identification con detección de cortes y perfil de ropa
====================================================================================
Mejoras sobre v2:
  - Detección de cortes de escena: cierra tramos al cambiar de plano
  - Perfil de color de ropa (HSV): identifica por colores de camiseta/pantalón
  - Auto-aprendizaje de ropa: cuando la cara confirma, guarda el perfil de color
  - Combinación de 3 señales: cara (peso 5) + ReID (peso 2) + ropa (peso 1)
"""

import cv2
import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

# ============================================================
# RUTAS
# ============================================================
SCRIPT_DIR = Path(__file__).parent
YUNET_PATH = str(SCRIPT_DIR / "yunet.onnx")
SFACE_PATH = str(SCRIPT_DIR / "sface.onnx")
YOLO_PATH = str(SCRIPT_DIR / "yolo11n.pt")
CARPETA_ROSTROS = str(SCRIPT_DIR / "rostros")
CARPETA_VIDEOS = str(SCRIPT_DIR / "videos")
CARPETA_SALIDA = str(SCRIPT_DIR / "resultados")

# ============================================================
# PARÁMETROS
# ============================================================
# ReID (MobileNetV3)
UMBRAL_REID = 0.45

# Cara (YuNet+SFace)
UMBRAL_CONFIANZA_CARA = 0.50

# Ropa (histogramas HSV) - nueva señal
UMBRAL_ROPA = 0.60               # Similitud mínima de color de ropa
BINS_HUE = 30                    # Bins para el canal Hue (color)
BINS_SAT = 32                    # Bins para el canal Saturación

# Tracking
MAX_FRAMES_GRACIA = 3            # Bajado de 5 a 3 para cerrar más rápido

# Cortes de escena
UMBRAL_CORTE_ESCENA = 30.0       # Diferencia media entre frames para detectar corte

# Fusión (post-procesado)
MERGE_GAP_SECONDS = 0.5          # Bajado: solo fusionar si el hueco es < 0.5 segundos
NO_MERGE_ACROSS_CUTS = True      # No fusionar a través de cortes de escena

# Galería dinámica
MAX_GALLERY_PER_PERSON = 30
GALLERY_UPDATE_INTERVAL = 10

# Iluminación
BRILLO_OBJETIVO = 110

# ============================================================
# MODELOS
# ============================================================

class ReIDExtractor:
    """Extrae embeddings de apariencia completa usando MobileNetV3."""

    def __init__(self):
        print("  Cargando modelo ReID (MobileNetV3)...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.model.classifier = nn.Identity()
        self.model.to(self.device)
        self.model.eval()
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def extract(self, img, bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h_img, w_img = img.shape[:2]
        crop = img[max(0, y1):min(h_img, y2), max(0, x1):min(w_img, x2)]
        if crop.size == 0:
            return None
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.transform(crop_rgb).unsqueeze(0).to(self.device)
        embedding = self.model(tensor).cpu().numpy().flatten()
        norm = np.linalg.norm(embedding)
        if norm > 1e-6:
            embedding = embedding / norm
        return embedding


class FaceRecognizer:
    """Detecta y reconoce caras con YuNet + SFace."""

    def __init__(self):
        print("  Cargando modelo facial (YuNet+SFace)...")
        self.detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (640, 640))
        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")

    def detect_and_embed(self, img):
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        ok, faces = self.detector.detect(img)
        if not ok or faces is None:
            return []
        results = []
        for f in faces:
            if f[-1] < 0.5:
                continue
            aligned = self.recognizer.alignCrop(img, f)
            emb = self.recognizer.feature(aligned).flatten()
            emb /= (np.linalg.norm(emb) + 1e-6)
            results.append((f[0:4].astype(int), emb, f[-1]))
        return results


# ============================================================
# PERFIL DE ROPA (HISTOGRAMAS HSV)
# ============================================================

def extraer_perfil_ropa(img, bbox):
    """Extrae histogramas de color de la ropa (parte superior e inferior del cuerpo).
    Funciona desde cualquier ángulo: frente, espaldas, perfil."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h_img, w_img = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    alto = y2 - y1
    ancho = x2 - x1
    if alto < 30 or ancho < 15:
        return None

    # Dividir en zona superior (torso: 25%-55%) e inferior (piernas: 55%-85%)
    # Evitamos la cabeza (0-25%) y los pies (85-100%)
    torso_y1 = y1 + int(alto * 0.25)
    torso_y2 = y1 + int(alto * 0.55)
    piernas_y1 = y1 + int(alto * 0.55)
    piernas_y2 = y1 + int(alto * 0.85)

    # Reducir ancho un poco para evitar bordes/fondo (centro 70%)
    margen_x = int(ancho * 0.15)
    cx1 = x1 + margen_x
    cx2 = x2 - margen_x

    torso = img[torso_y1:torso_y2, cx1:cx2]
    piernas = img[piernas_y1:piernas_y2, cx1:cx2]

    if torso.size == 0 or piernas.size == 0:
        return None

    # Convertir a HSV y calcular histogramas 2D (Hue+Saturation)
    torso_hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    piernas_hsv = cv2.cvtColor(piernas, cv2.COLOR_BGR2HSV)

    hist_torso = cv2.calcHist([torso_hsv], [0, 1], None,
                              [BINS_HUE, BINS_SAT], [0, 180, 0, 256])
    cv2.normalize(hist_torso, hist_torso)

    hist_piernas = cv2.calcHist([piernas_hsv], [0, 1], None,
                                [BINS_HUE, BINS_SAT], [0, 180, 0, 256])
    cv2.normalize(hist_piernas, hist_piernas)

    return (hist_torso.flatten(), hist_piernas.flatten())


def comparar_ropa(perfil_a, perfil_b):
    """Compara dos perfiles de ropa usando correlación de histogramas."""
    if perfil_a is None or perfil_b is None:
        return 0.0
    torso_a, piernas_a = perfil_a
    torso_b, piernas_b = perfil_b

    # Correlación entre histogramas (1.0 = idéntico, 0.0 = nada que ver)
    score_torso = cv2.compareHist(
        torso_a.reshape(BINS_HUE, BINS_SAT).astype(np.float32),
        torso_b.reshape(BINS_HUE, BINS_SAT).astype(np.float32),
        cv2.HISTCMP_CORREL)
    score_piernas = cv2.compareHist(
        piernas_a.reshape(BINS_HUE, BINS_SAT).astype(np.float32),
        piernas_b.reshape(BINS_HUE, BINS_SAT).astype(np.float32),
        cv2.HISTCMP_CORREL)

    # Media ponderada (torso suele ser más visible y discriminativo)
    return score_torso * 0.6 + score_piernas * 0.4


# ============================================================
# GALERÍA
# ============================================================

class PersonGallery:
    """Galería multi-señal: ReID + cara + ropa."""

    def __init__(self):
        self.reid_gallery = {}   # {nombre: [emb, ...]}
        self.face_gallery = {}   # {nombre: [emb, ...]}
        self.ropa_gallery = {}   # {nombre: [(hist_torso, hist_piernas), ...]}

    def add_reid(self, name, emb):
        if name not in self.reid_gallery:
            self.reid_gallery[name] = []
        for existing in self.reid_gallery[name]:
            if np.dot(emb, existing) > 0.98:
                return
        self.reid_gallery[name].append(emb.copy())
        if len(self.reid_gallery[name]) > MAX_GALLERY_PER_PERSON:
            self.reid_gallery[name].pop(0)

    def add_face(self, name, emb):
        if name not in self.face_gallery:
            self.face_gallery[name] = []
        self.face_gallery[name].append(emb.copy())

    def add_ropa(self, name, perfil):
        if perfil is None:
            return
        if name not in self.ropa_gallery:
            self.ropa_gallery[name] = []
        # Evitar duplicados muy similares
        for existing in self.ropa_gallery[name]:
            if comparar_ropa(perfil, existing) > 0.95:
                return
        self.ropa_gallery[name].append(perfil)
        if len(self.ropa_gallery[name]) > MAX_GALLERY_PER_PERSON:
            self.ropa_gallery[name].pop(0)

    def match_face(self, face_emb):
        """Busca coincidencia facial. Devuelve (nombre, score)."""
        if face_emb is None:
            return "desconocido", 0.0
        best_name = "desconocido"
        best_score = -1
        for name, embs in self.face_gallery.items():
            if not embs:
                continue
            mean_f = np.mean(embs, axis=0)
            mean_f /= (np.linalg.norm(mean_f) + 1e-6)
            score = float(np.dot(face_emb, mean_f))
            if score > UMBRAL_CONFIANZA_CARA and score > best_score:
                best_score = score
                best_name = name
        return best_name, best_score

    def match_reid(self, reid_emb):
        """Busca coincidencia ReID. Devuelve (nombre, score)."""
        if reid_emb is None:
            return "desconocido", 0.0
        best_name = "desconocido"
        best_score = -1
        for name, embs in self.reid_gallery.items():
            if not embs:
                continue
            scores = [float(np.dot(reid_emb, e)) for e in embs]
            max_s = max(scores)
            if max_s > UMBRAL_REID and max_s > best_score:
                best_score = max_s
                best_name = name
        return best_name, best_score

    def match_ropa(self, perfil):
        """Busca coincidencia por ropa. Devuelve (nombre, score)."""
        if perfil is None:
            return "desconocido", 0.0
        best_name = "desconocido"
        best_score = -1
        for name, perfiles in self.ropa_gallery.items():
            if not perfiles:
                continue
            scores = [comparar_ropa(perfil, p) for p in perfiles]
            max_s = max(scores)
            if max_s > UMBRAL_ROPA and max_s > best_score:
                best_score = max_s
                best_name = name
        return best_name, best_score

    def get_person_names(self):
        return list(self.reid_gallery.keys())


def cargar_galeria(reid_model, face_model):
    """Carga fotos de referencia y construye galería multi-señal."""
    print("\nConstruyendo galería desde fotos de referencia...")
    gallery = PersonGallery()

    for d in sorted(Path(CARPETA_ROSTROS).iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        n_reid, n_face, n_ropa = 0, 0, 0

        for imgp in sorted(d.glob("*.*")):
            img = cv2.imread(str(imgp))
            if img is None:
                continue

            h, w = img.shape[:2]

            # ReID embedding (cuerpo completo de la foto)
            reid_emb = reid_model.extract(img, [0, 0, w, h])
            if reid_emb is not None:
                gallery.add_reid(name, reid_emb)
                n_reid += 1

            # Perfil de ropa (de la foto completa)
            perfil = extraer_perfil_ropa(img, [0, 0, w, h])
            if perfil is not None:
                gallery.add_ropa(name, perfil)
                n_ropa += 1

            # Cara
            faces = face_model.detect_and_embed(img)
            if faces:
                _, face_emb, _ = max(faces, key=lambda x: x[2])
                gallery.add_face(name, face_emb)
                n_face += 1

        print(f"  ✓ {name}: {n_reid} ReID, {n_face} cara, {n_ropa} ropa")

    if not gallery.get_person_names():
        print("\n❌ ERROR: No se encontraron referencias. Añade fotos en:", CARPETA_ROSTROS)

    return gallery


# ============================================================
# UTILIDADES
# ============================================================

def segundos_a_timecode(s):
    s = int(round(s))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def detectar_corte_escena(frame_actual, frame_anterior):
    """Detecta si ha habido un corte de cámara entre dos frames."""
    if frame_anterior is None:
        return False
    g1 = cv2.cvtColor(frame_actual, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(frame_anterior, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(g1, g2)
    return float(np.mean(diff)) > UMBRAL_CORTE_ESCENA


def ajustar_iluminacion(frame):
    brillo = np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if brillo > 90:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


# ============================================================
# PROCESAMIENTO PRINCIPAL
# ============================================================

def procesar_video(path, reid_model, face_model, yolo_model, gallery):
    """Procesa un vídeo y devuelve tramos de aparición por persona."""
    nombre_v = os.path.basename(path)
    print(f"\nProcesando: {nombre_v}")

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    personajes = gallery.get_person_names()
    if not personajes:
        cap.release()
        return {}, []

    # Estado de minutado por persona
    state = {p: {"open": False, "start": 0.0, "last": 0.0} for p in personajes}
    tramos = {p: [] for p in personajes}
    # Para marcar segundos donde hubo corte de escena
    cortes_en_segundo = []

    # Tracking
    track_map = {}

    frame_anterior = None
    f = 0
    gracia_seg = MAX_FRAMES_GRACIA / fps

    pbar = tqdm(total=total, desc="Analizando")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        seg_actual = f / fps
        frame_proc = ajustar_iluminacion(frame)

        # --- Detección de corte de escena ---
        hay_corte = detectar_corte_escena(frame, frame_anterior)
        frame_anterior = frame.copy()

        if hay_corte:
            # Solo registrar el corte para evitar fusionar tramos a través de él.
            # NO cerramos tramos ni reseteamos tracks, porque un cambio visual
            # brusco (giro de cámara, zoom) no significa que la persona se haya ido.
            # Los tramos se cierran SOLO cuando YOLO deja de detectar a la persona.
            cortes_en_segundo.append(seg_actual)

        # --- YOLO Tracking ---
        results = yolo_model.track(frame_proc, persist=True, classes=[0], verbose=False)
        visible_ahora = {p: False for p in personajes}

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)

            for bbox, tid in zip(boxes, ids):
                if tid not in track_map:
                    track_map[tid] = {
                        "name": "desconocido",
                        "votos": {p: 0 for p in personajes},
                        "total_votos": 0,
                    }

                track = track_map[tid]

                # === SEÑAL 1: ReID (cuerpo completo) ===
                reid_emb = reid_model.extract(frame_proc, bbox)

                # === SEÑAL 2: Cara (zona superior) ===
                face_emb = None
                h_b = int(bbox[3] - bbox[1])
                if h_b > 50:
                    y_fin = int(bbox[1] + h_b * 0.55)
                    rec = frame_proc[int(bbox[1]):y_fin, int(bbox[0]):int(bbox[2])]
                    if rec.size > 0:
                        faces = face_model.detect_and_embed(rec)
                        if faces:
                            face_emb = max(faces, key=lambda x: x[2])[1]

                # === SEÑAL 3: Ropa (histogramas de color) ===
                perfil_ropa = extraer_perfil_ropa(frame_proc, bbox)

                # === Votar con las 3 señales ===
                confirmado_cara = False

                # Cara: peso 5 (máxima fiabilidad)
                face_name, face_score = gallery.match_face(face_emb)
                if face_name != "desconocido":
                    track["votos"][face_name] += 5
                    track["total_votos"] += 5
                    confirmado_cara = True

                    # Auto-aprendizaje: guardar ReID + ropa cuando cara confirma
                    if reid_emb is not None and f % GALLERY_UPDATE_INTERVAL == 0:
                        gallery.add_reid(face_name, reid_emb)
                    if perfil_ropa is not None and f % GALLERY_UPDATE_INTERVAL == 0:
                        gallery.add_ropa(face_name, perfil_ropa)

                # ReID: peso 2 (buena fiabilidad)
                reid_name, reid_score = gallery.match_reid(reid_emb)
                if reid_name != "desconocido":
                    track["votos"][reid_name] += 2
                    track["total_votos"] += 2

                # Ropa: peso 1 (señal complementaria)
                ropa_name, ropa_score = gallery.match_ropa(perfil_ropa)
                if ropa_name != "desconocido":
                    track["votos"][ropa_name] += 1
                    track["total_votos"] += 1

                # === Decidir identidad por mayoría ponderada ===
                if track["total_votos"] >= 3:
                    max_v = max(track["votos"].values())
                    ganadores = [p for p, v in track["votos"].items() if v == max_v]
                    if ganadores:
                        # Requiere al menos 40% de los votos totales
                        ratio = max_v / (track["total_votos"] + 1e-6)
                        if ratio > 0.35:
                            track["name"] = ganadores[0]

                # Marcar como visible
                if track["name"] in personajes:
                    visible_ahora[track["name"]] = True

        # --- Actualizar tramos de minutado ---
        for p in personajes:
            if visible_ahora[p]:
                if not state[p]["open"]:
                    state[p]["open"] = True
                    state[p]["start"] = seg_actual
                state[p]["last"] = seg_actual
            elif state[p]["open"]:
                if (seg_actual - state[p]["last"]) > gracia_seg:
                    tramos[p].append((state[p]["start"], state[p]["last"]))
                    state[p]["open"] = False

        f += 1
        pbar.update(1)

    # Cerrar tramos abiertos al final
    for p in personajes:
        if state[p]["open"]:
            tramos[p].append((state[p]["start"], state[p]["last"]))

    cap.release()
    pbar.close()
    return tramos, cortes_en_segundo


def fusionar_tramos(tramos_persona, cortes, merge_gap=MERGE_GAP_SECONDS):
    """Fusiona tramos cercanos, pero NUNCA a través de un corte de escena."""
    if not tramos_persona:
        return []

    tramos_persona = sorted(tramos_persona, key=lambda x: x[0])
    resultado = []
    cur_s, cur_e = tramos_persona[0]

    for ns, ne in tramos_persona[1:]:
        gap = ns - cur_e
        # Solo fusionar si el gap es pequeño Y no hay un corte de escena en medio
        hay_corte_en_medio = any(cur_e <= c <= ns for c in cortes)

        if gap <= merge_gap and not hay_corte_en_medio:
            cur_e = max(cur_e, ne)
        else:
            resultado.append((cur_s, cur_e))
            cur_s, cur_e = ns, ne

    resultado.append((cur_s, cur_e))
    return resultado


# ============================================================
# EXPORTACIÓN A EXCEL
# ============================================================

def exportar_excel(tramos, video_name, carpeta_salida):
    """Exporta tramos en formato horizontal (TC_IN, TC_OUT por persona)."""
    personajes = [p for p in tramos if tramos[p]]
    if not personajes:
        print(f"\n⚠️  No se detectaron personajes en {video_name}")
        return

    max_rows = max(len(tramos[p]) for p in personajes)
    data = []

    # Fila de cabecera: nombre de cada persona (ocupando 2 columnas)
    header = []
    for p in personajes:
        header.extend([p, ""])
    data.append(header)

    # Filas de datos
    for i in range(max_rows):
        row = []
        for p in personajes:
            if i < len(tramos[p]):
                inicio, fin = tramos[p][i]
                row.extend([segundos_a_timecode(inicio), segundos_a_timecode(fin)])
            else:
                row.extend(["", ""])
        data.append(row)

    out = os.path.join(carpeta_salida, os.path.splitext(video_name)[0] + "_v2.xlsx")
    pd.DataFrame(data).to_excel(out, index=False, header=False)
    print(f"\n✓ Resultado guardado: {out}")
    # Mostrar resumen
    for p in personajes:
        print(f"  {p}: {len(tramos[p])} tramo(s)")


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 60)
    print("  MINUTADOR v2.1 — ReID + Ropa + Cortes de escena")
    print("=" * 60)

    print("\nCargando modelos...")
    reid = ReIDExtractor()
    face = FaceRecognizer()
    yolo = YOLO(YOLO_PATH)
    print("  ✓ YOLO cargado")
    print("Modelos listos.\n")

    gallery = cargar_galeria(reid, face)

    if not gallery.get_person_names():
        return

    os.makedirs(CARPETA_SALIDA, exist_ok=True)

    videos = [f for f in os.listdir(CARPETA_VIDEOS)
              if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))]

    if not videos:
        print(f"\n❌ No hay vídeos en {CARPETA_VIDEOS}")
        return

    for v in videos:
        tramos_raw, cortes = procesar_video(
            os.path.join(CARPETA_VIDEOS, v),
            reid, face, yolo, gallery
        )
        # Fusionar tramos cercanos (respetando cortes de escena)
        tramos_final = {}
        for p in tramos_raw:
            tramos_final[p] = fusionar_tramos(tramos_raw[p], cortes)

        exportar_excel(tramos_final, v, CARPETA_SALIDA)

    print("\n" + "=" * 60)
    print("  ✓ Procesamiento completado")
    print("=" * 60)


if __name__ == "__main__":
    main()
