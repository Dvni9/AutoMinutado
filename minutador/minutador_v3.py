"""
Minutador v3.0 - CLIP-ReID (ViT-L/14) + Face + Ropa
=====================================================
Arquitectura de máxima calidad:
  - CLIP ViT-L/14 como backbone ReID principal (768-dim embeddings)
  - YuNet + SFace para reconocimiento facial
  - Histogramas HSV para perfil de color de ropa
  - YOLO11n tracking con propagación inteligente de identidad
  - Evaluación lazy: CLIP recalcula según confianza del track
  - Sistema de votos: cara (x8) + CLIP-ReID (x5) + ropa (x1)

Dependencias adicionales respecto a v2:
  pip install transformers Pillow insightface onnxruntime
"""

import cv2
import numpy as np
import pandas as pd
import os
import torch
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel
from ultralytics import YOLO

try:
    from insightface.app import FaceAnalysis
except ImportError:
    pass

# ============================================================
# RUTAS
# ============================================================
SCRIPT_DIR = Path(__file__).parent
YUNET_PATH  = str(SCRIPT_DIR / "yunet.onnx")
SFACE_PATH  = str(SCRIPT_DIR / "sface.onnx")
YOLO_PATH   = str(SCRIPT_DIR / "yolo11n.pt")
CARPETA_ROSTROS = str(SCRIPT_DIR / "rostros")
CARPETA_VIDEOS  = str(SCRIPT_DIR / "videos")
CARPETA_SALIDA  = str(SCRIPT_DIR / "resultados")

# ============================================================
# PARÁMETROS
# ============================================================

CLIP_MODEL_NAME       = "openai/clip-vit-large-patch14"
UMBRAL_CLIP           = 0.72  # Subido a 0.72 para ser más estricto con los parecidos
UMBRAL_CARA           = 0.50
UMBRAL_ROPA           = 0.60

BINS_HUE              = 30
BINS_SAT              = 32

# Timing
MAX_FRAMES_GRACIA     = 2
MERGE_GAP_SECONDS     = 0.75   
MIN_DURATION_SECONDS  = 0.5   

MAX_PROPAGATE_FRAMES  = 180   

UMBRAL_CORTE_ESCENA   = 30.0

MAX_GALLERY_PER_PERSON  = 50
GALLERY_UPDATE_INTERVAL = 10

BRILLO_OBJETIVO       = 110

PESO_CARA = 8
PESO_CLIP = 5
PESO_ROPA = 1

# CLIP/cara se recalculan cada N frames según confianza del track.
# Configurado para MÁXIMA CALIDAD (se evalúa casi continuamente)
CLIP_STRIDE_UNKNOWN   = 1
CLIP_STRIDE_KNOWN     = 3
CLIP_STRIDE_HIGHCONF  = 5
CLIP_SCORE_HIGH       = 0.75

# ============================================================
# MODELOS
# ============================================================

class CLIPReIDExtractor:
    """
    Extrae embeddings de apariencia de personas usando CLIP ViT-L/14.
    Genera vectores de 768 dimensiones, significativamente más ricos
    que el MobileNetV3 genérico de la v2.
    """

    def __init__(self):
        print(f"  Cargando CLIP {CLIP_MODEL_NAME}...")
        print("  (Primera ejecución: descarga ~1.7 GB desde HuggingFace)")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model     = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()
        print(f"  ✓ CLIP ViT-L/14 listo en {self.device}")

    @torch.no_grad()
    def extract(self, img_bgr, bbox=None):
        """
        Extrae embedding L2-normalizado de 768 dims.
        Si bbox es None procesa la imagen completa.
        """
        if bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = img_bgr.shape[:2]
            crop = img_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        else:
            crop = img_bgr

        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 10:
            return None

        pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if hasattr(self.processor, "image_processor"):
            inputs = self.processor.image_processor(images=pil_img, return_tensors="pt")
        else:
            inputs = self.processor.feature_extractor(images=pil_img, return_tensors="pt")
        pixel_values  = inputs["pixel_values"].to(self.device)
        # Llamamos directamente al pipeline interno:
        # vision_model → pooler_output → visual_projection → embedding 768-dim
        vision_out    = self.model.vision_model(pixel_values=pixel_values)
        pooled        = vision_out.pooler_output           # (1, 1024)
        feats         = self.model.visual_projection(pooled)  # (1, 768)
        emb           = feats.cpu().numpy().flatten().astype(np.float32)
        norm    = np.linalg.norm(emb)
        if norm > 1e-6:
            emb = emb / norm
        return emb


class FaceRecognizer:

    """Detecta y reconoce caras con InsightFace (ArcFace)."""

    def __init__(self):
        print("  Cargando modelo facial (InsightFace/ArcFace)...")
        try:
            # buffalo_l es el pack por defecto que incluye RetinaFace y ArcFace
            self.app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            self.app.prepare(ctx_id=0, det_size=(640, 640))
        except NameError:
            print("  [!] Error: insightface no está instalado. Ejecuta: pip install insightface onnxruntime")
            raise

    def detect_and_embed(self, img):
        faces = self.app.get(img)
        if not faces:
            return []
        
        results = []
        for f in faces:
            if f.det_score < 0.5:
                continue
            emb = f.embedding.flatten()
            emb /= (np.linalg.norm(emb) + 1e-6)
            bbox = f.bbox.astype(int)
            results.append((bbox, emb, float(f.det_score)))
        return results


# ============================================================
# PERFIL DE ROPA (HISTOGRAMAS HSV)
# ============================================================

def extraer_perfil_ropa(img, bbox):
    """Extrae histogramas de color de torso y piernas, invariante al ángulo de cámara."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h_img, w_img = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    alto, ancho = y2 - y1, x2 - x1
    if alto < 30 or ancho < 15:
        return None

    # Zona torso: 25%-55% de altura; zona piernas: 55%-85%
    ty1 = y1 + int(alto * 0.25);  ty2 = y1 + int(alto * 0.55)
    py1 = y1 + int(alto * 0.55);  py2 = y1 + int(alto * 0.85)
    mx  = int(ancho * 0.15)
    cx1, cx2 = x1 + mx, x2 - mx

    torso   = img[ty1:ty2, cx1:cx2]
    piernas = img[py1:py2, cx1:cx2]
    if torso.size == 0 or piernas.size == 0:
        return None

    def _hist2d(region):
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        h_  = cv2.calcHist([hsv], [0, 1], None, [BINS_HUE, BINS_SAT], [0, 180, 0, 256])
        cv2.normalize(h_, h_)
        return h_.flatten()

    return (_hist2d(torso), _hist2d(piernas))


def comparar_ropa(a, b):
    if a is None or b is None:
        return 0.0
    ta, pa = a;  tb, pb = b
    st = cv2.compareHist(ta.reshape(BINS_HUE, BINS_SAT).astype(np.float32),
                         tb.reshape(BINS_HUE, BINS_SAT).astype(np.float32),
                         cv2.HISTCMP_CORREL)
    sp = cv2.compareHist(pa.reshape(BINS_HUE, BINS_SAT).astype(np.float32),
                         pb.reshape(BINS_HUE, BINS_SAT).astype(np.float32),
                         cv2.HISTCMP_CORREL)
    return st * 0.6 + sp * 0.4


# ============================================================
# GALERÍA MULTI-SEÑAL
# ============================================================

class PersonGallery:
    """Galería de embeddings: CLIP-ReID + Cara + Ropa."""

    def __init__(self):
        self.clip_gallery = {}
        self.face_gallery = {}
        self.ropa_gallery = {}

    # ---- añadir ----

    def add_clip(self, name, emb):
        store = self.clip_gallery
        if name not in store:
            store[name] = []
        for e in store[name]:
            if np.dot(emb, e) > 0.98:   # dedup
                return
        store[name].append(emb.copy())
        if len(store[name]) > MAX_GALLERY_PER_PERSON:
            store[name].pop(0)

    def add_face(self, name, emb):
        store = self.face_gallery
        if name not in store:
            store[name] = []
        store[name].append(emb.copy())
        if len(store[name]) > MAX_GALLERY_PER_PERSON:
            store[name].pop(0)

    def add_ropa(self, name, perfil):
        if perfil is None:
            return
        store = self.ropa_gallery
        if name not in store:
            store[name] = []
        for p in store[name]:
            if comparar_ropa(perfil, p) > 0.95:
                return
        store[name].append(perfil)
        if len(store[name]) > MAX_GALLERY_PER_PERSON:
            store[name].pop(0)

    # ---- matching ----

    def match_clip(self, emb):
        if emb is None:
            return "desconocido", 0.0
        best_name, best_score = "desconocido", -1.0
        for name, embs in self.clip_gallery.items():
            if not embs:
                continue
            s = max(float(np.dot(emb, e)) for e in embs)
            if s > UMBRAL_CLIP and s > best_score:
                best_score, best_name = s, name
        return best_name, best_score

    def match_face(self, emb):
        if emb is None:
            return "desconocido", 0.0
        best_name, best_score = "desconocido", -1.0
        for name, embs in self.face_gallery.items():
            if not embs:
                continue
            s = max(float(np.dot(emb, e)) for e in embs)
            if s > UMBRAL_CARA and s > best_score:
                best_score, best_name = s, name
        return best_name, best_score

    def match_ropa(self, perfil):
        if perfil is None:
            return "desconocido", 0.0
        best_name, best_score = "desconocido", -1.0
        for name, perfiles in self.ropa_gallery.items():
            if not perfiles:
                continue
            s = max(comparar_ropa(perfil, p) for p in perfiles)
            if s > UMBRAL_ROPA and s > best_score:
                best_score, best_name = s, name
        return best_name, best_score

    def get_person_names(self):
        return list(self.clip_gallery.keys())


def cargar_galeria(clip_model, face_model):
    """Construye la galería multi-señal desde las fotos de referencia."""
    print("\nConstruyendo galería desde fotos de referencia...")
    gallery = PersonGallery()

    for d in sorted(Path(CARPETA_ROSTROS).iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        n_clip = n_face = n_ropa = 0

        for imgp in sorted(d.glob("*.*")):
            img = cv2.imread(str(imgp))
            if img is None:
                continue
            h, w = img.shape[:2]

            emb_clip = clip_model.extract(img)        # imagen completa
            if emb_clip is not None:
                gallery.add_clip(name, emb_clip)
                n_clip += 1

            perfil = extraer_perfil_ropa(img, [0, 0, w, h])
            if perfil is not None:
                gallery.add_ropa(name, perfil)
                n_ropa += 1

            faces = face_model.detect_and_embed(img)
            if faces:
                _, face_emb, _ = max(faces, key=lambda x: x[2])
                gallery.add_face(name, face_emb)
                n_face += 1

        print(f"  {name}: {n_clip} CLIP, {n_face} cara, {n_ropa} ropa")

    if not gallery.get_person_names():
        print("\nERROR: No hay referencias. Añade fotos en:", CARPETA_ROSTROS)

    return gallery


# ============================================================
# UTILIDADES
# ============================================================

def segundos_a_timecode(s):
    s = int(round(s))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def detectar_corte_escena(frame_actual, frame_anterior):
    if frame_anterior is None:
        return False
    g1 = cv2.cvtColor(frame_actual, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(frame_anterior, cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(g1, g2))) > UMBRAL_CORTE_ESCENA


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

def procesar_video(path, clip_model, face_model, yolo_model, gallery):
    """Procesa un vídeo en dos pasadas (Arquitectura Track-then-Classify)"""
    nombre_v = os.path.basename(path)
    print(f"\nProcesando: {nombre_v}")

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    personajes = gallery.get_person_names()

    if not personajes:
        cap.release()
        return {}, []

    # --- PASADA 1: YOLO Tracking y Muestreo Rápido ---
    print("  [Pasada 1] Detección y muestreo rápido...")
    # tracklets guarda la historia completa de un ID de YOLO
    tracklets = {} 
    
    # Mapeo dinámico para dividir tracklets al detectar cortes de escena
    yolo_to_tracklet = {}
    next_tracklet_id = 0
    cortes = []
    
    frame_anterior = None
    pbar = tqdm(total=total, desc="Pasada 1")
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # --- Detección de corte de escena ---
        hay_corte = detectar_corte_escena(frame, frame_anterior)
        frame_anterior = frame.copy()
        if hay_corte:
            yolo_to_tracklet.clear()
            cortes.append(f / fps)

        frame_proc = ajustar_iluminacion(frame)
        # Usamos ByteTrack por defecto: es el más rápido. Si en el futuro
        # se pierden IDs en cruces complejos, cambiar a "botsort.yaml"
        results = yolo_model.track(frame_proc, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids   = results[0].boxes.id.cpu().numpy().astype(int)

            for bbox, tid in zip(boxes, ids):
                if tid not in yolo_to_tracklet:
                    yolo_to_tracklet[tid] = next_tracklet_id
                    next_tracklet_id += 1
                
                custom_tid = yolo_to_tracklet[tid]

                if custom_tid not in tracklets:
                    tracklets[custom_tid] = {
                        "frames": [],       # lista de (frame_idx, timestamp)
                        "bboxes": [],       # lista de bounding boxes
                        "samples": {},      # frame_idx -> votos_dict
                        "muestras": 0,
                        "face_matches": {p: 0 for p in personajes + ["desconocido"]}
                    }

                t = tracklets[custom_tid]
                t["frames"].append((f, f/fps))
                t["bboxes"].append(bbox)

                # Muestreo rápido: analizamos 1 vez cada 15 frames (cada 0.5s)
                if len(t["frames"]) % 15 == 1:
                    t["muestras"] += 1
                    
                    votos_sample = {p: 0.0 for p in personajes}
                    votos_sample["desconocido"] = 2.0  # Base para evitar que cualquier ruido gane fácilmente
                    
                    # 1. CLIP-ReID
                    emb_clip = clip_model.extract(frame_proc, bbox)
                    c_name, c_score = gallery.match_clip(emb_clip)
                    if c_name != "desconocido":
                        votos_sample[c_name] += c_score * PESO_CLIP
                    else:
                        votos_sample["desconocido"] += 1.0 * PESO_CLIP

                    # 2. Cara (SFace)
                    f_name, f_score = "desconocido", 0.0
                    h_b = int(bbox[3] - bbox[1])
                    if h_b > 50:
                        y_fin = int(bbox[1] + h_b * 0.55)
                        rec = frame_proc[int(bbox[1]):y_fin, int(bbox[0]):int(bbox[2])]
                        if rec.size > 0:
                            faces = face_model.detect_and_embed(rec)
                            if faces:
                                face_emb = max(faces, key=lambda x: x[2])[1]
                                f_name, f_score = gallery.match_face(face_emb)
                                if f_name != "desconocido":
                                    votos_sample[f_name] += f_score * PESO_CARA
                                    t["face_matches"][f_name] += 1
                                else:
                                    votos_sample["desconocido"] += 1.0 * PESO_CARA
                                    t["face_matches"]["desconocido"] += 1

                    # 3. Ropa (HSV)
                    r_name, r_score = "desconocido", 0.0
                    perfil_ropa = extraer_perfil_ropa(frame_proc, bbox)
                    if perfil_ropa is not None:
                        r_name, r_score = gallery.match_ropa(perfil_ropa)
                        if r_name != "desconocido":
                            votos_sample[r_name] += r_score * PESO_ROPA
                        else:
                            votos_sample["desconocido"] += 1.0 * PESO_ROPA
                            
                    t["samples"][f] = votos_sample

                    # Log en tiempo real de la Pasada 1
                    ganador_sample = max(votos_sample, key=votos_sample.get)
                    c_score_print = c_score if c_name != "desconocido" else 0.0
                    f_score_print = f_score if f_name != "desconocido" else 0.0
                    r_score_print = r_score if r_name != "desconocido" else 0.0
                    segundos = f / fps
                    pbar.write(f"[F:{f} | {segundos:.1f}s] ID {custom_tid} -> Ganador: {ganador_sample} (CLIP: {c_name} ({c_score_print:.2f}), Cara: {f_name} ({f_score_print:.2f}), Ropa: {r_name} ({r_score_print:.2f}))")

        f += 1
        pbar.update(1)

    cap.release()
    pbar.close()

    # Revisamos quién ha ganado en general para saber si es dudoso
    dudosos = []
    for tid, t in tracklets.items():
        if not t["samples"]:
            continue
            
        ganadores = [max(v, key=v.get) for v in t["samples"].values()]
        # Si la mayoría de sus muestras dieron "desconocido", es dudoso
        if ganadores.count("desconocido") > len(ganadores) / 2:
            if len(t["frames"]) >= 10:
                dudosos.append(tid)

    # --- PASADA 2: Refinamiento Quirúrgico ---
    if dudosos:
        print(f"  [Pasada 2] Analizando con lupa {len(dudosos)} tramos dudosos...")
        cap = cv2.VideoCapture(path)
        pbar = tqdm(total=total, desc="Pasada 2")
        f = 0
        
        # Mapa para saber en qué frames hay que detenerse a mirar (frame_idx -> [(tid, bbox)])
        frames_a_analizar = {}
        for tid in dudosos:
            t = tracklets[tid]
            # Muestreo intenso: cada 3 frames en los momentos conflictivos
            for i, (f_idx, seg) in enumerate(t["frames"]):
                if i % 3 == 0:
                    frames_a_analizar.setdefault(f_idx, []).append((tid, t["bboxes"][i]))

        while True:
            ok, frame = cap.read()
            if not ok: break

            if f in frames_a_analizar:
                frame_proc = ajustar_iluminacion(frame)
                for tid, bbox in frames_a_analizar[f]:
                    t = tracklets[tid]
                    
                    votos_sample = {p: 0.0 for p in personajes}
                    votos_sample["desconocido"] = 2.0  # Base para evitar que cualquier ruido gane fácilmente
                    
                    emb_clip = clip_model.extract(frame_proc, bbox)
                    c_name, c_score = gallery.match_clip(emb_clip)
                    if c_name != "desconocido":
                        votos_sample[c_name] += c_score * PESO_CLIP
                    else:
                        votos_sample["desconocido"] += 1.0 * PESO_CLIP

                    f_name, f_score = "desconocido", 0.0
                    h_b = int(bbox[3] - bbox[1])
                    if h_b > 50:
                        y_fin = int(bbox[1] + h_b * 0.55)
                        rec = frame_proc[int(bbox[1]):y_fin, int(bbox[0]):int(bbox[2])]
                        if rec.size > 0:
                            faces = face_model.detect_and_embed(rec)
                            if faces:
                                face_emb = max(faces, key=lambda x: x[2])[1]
                                f_name, f_score = gallery.match_face(face_emb)
                                if f_name != "desconocido":
                                    votos_sample[f_name] += f_score * PESO_CARA
                                    t["face_matches"][f_name] += 1
                                else:
                                    votos_sample["desconocido"] += 1.0 * PESO_CARA
                                    t["face_matches"]["desconocido"] += 1
                                    
                    t["samples"][f] = votos_sample

                    # Log en tiempo real de la Pasada 2 (Refinamiento)
                    ganador_sample = max(votos_sample, key=votos_sample.get)
                    c_score_print = c_score if c_name != "desconocido" else 0.0
                    f_score_print = f_score if f_name != "desconocido" else 0.0
                    segundos = f / fps
                    pbar.write(f"  [Refinado F:{f} | {segundos:.1f}s] ID {tid} -> Ganador: {ganador_sample} (CLIP: {c_name} ({c_score_print:.2f}), Cara: {f_name} ({f_score_print:.2f}))")

            f += 1
            pbar.update(1)

        cap.release()
        pbar.close()

    # --- CONSTRUIR RESULTADO FINAL (EVALUACIÓN Y CONFIRMACIÓN POR TRACKLET) ---
    tramos_raw = {p: [] for p in personajes}
    for tid, t in tracklets.items():
        if not t["samples"]:
            continue
            
        votos_totales = {p: 0.0 for p in personajes}
        for v in t["samples"].values():
            for p in personajes:
                votos_totales[p] += v.get(p, 0.0)
                
        best_person = "desconocido"
        is_confirmed = False
        
        # 1. Contar coincidencias de cara
        face_matches = t.get("face_matches", {})
        known_face_matches = {p: face_matches.get(p, 0) for p in personajes}
        total_known_faces = sum(known_face_matches.values())
        desc_faces = face_matches.get("desconocido", 0)
        total_faces = total_known_faces + desc_faces
        
        if total_faces > 0:
            best_face_person = max(known_face_matches, key=known_face_matches.get)
            best_face_count = known_face_matches[best_face_person]
            
            # Para confirmar por cara:
            # - El personaje debe tener al menos una cara detectada.
            # - Sus detecciones de cara deben ser mayores o iguales que las caras "desconocido".
            if best_face_count > 0 and best_face_count >= desc_faces:
                best_person = best_face_person
                is_confirmed = True
                
        if not is_confirmed:
            # Fallback a votos si no se pudo confirmar por cara
            best_person = "desconocido"
            if personajes:
                best_person = max(votos_totales, key=votos_totales.get)
                if votos_totales[best_person] <= 0.0:
                    best_person = "desconocido"
            
            if best_person != "desconocido":
                wins = sum(1 for v in t["samples"].values() if max(v, key=v.get) == best_person)
                total_samples = len(t["samples"])
                
                # Criterio más estricto sin cara:
                # - Al menos 2 muestras ganadas (para evitar ruidos efímeros).
                # - Ratio de victorias superior o igual al 50%.
                if total_samples >= 2:
                    is_confirmed = (wins >= 2 and (wins / total_samples) >= 0.50)
                else:
                    is_confirmed = False
                     
        if is_confirmed and best_person != "desconocido":
            inicio = t["frames"][0][1]
            fin = t["frames"][-1][1]
            tramos_raw[best_person].append((inicio, fin))

    return tramos_raw, cortes


def fusionar_tramos(tramos_persona, cortes, merge_gap=MERGE_GAP_SECONDS):
    if not tramos_persona:
        return []
    
    tramos_persona = sorted(tramos_persona, key=lambda x: x[0])
    resultado_temp = []
    cur_s, cur_e = tramos_persona[0]

    # 1. Fusionar huecos
    for ns, ne in tramos_persona[1:]:
        gap = ns - cur_e
        # Solo fusionar si el gap es pequeño Y no hay un corte de escena en medio
        hay_corte_en_medio = any(cur_e <= c <= ns for c in cortes)
        if gap <= merge_gap and not hay_corte_en_medio:
            cur_e = max(cur_e, ne)
        else:
            resultado_temp.append((cur_s, cur_e))
            cur_s, cur_e = ns, ne

    resultado_temp.append((cur_s, cur_e))

    # 2. Filtrar tramos muy cortos (flashes/ruido)
    resultado_final = []
    for s, e in resultado_temp:
        if (e - s) >= MIN_DURATION_SECONDS:
            resultado_final.append((s, e))

    return resultado_final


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

    # Cabecera: nombre ocupa 2 columnas (TC_IN + TC_OUT)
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

    out = os.path.join(carpeta_salida, os.path.splitext(video_name)[0] + "_v3.xlsx")
    pd.DataFrame(data).to_excel(out, index=False, header=False)
    print(f"\n Resultado guardado: {out}")
    for p in personajes:
        print(f"  {p}: {len(tramos[p])} tramo(s)")


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 60)
    print("  MINUTADOR v3.0 — CLIP-ReID (ViT-L/14) + Face + Ropa")
    print("=" * 60)

    print("\nCargando modelos...")
    clip_model = CLIPReIDExtractor()
    face_model = FaceRecognizer()
    yolo_model = YOLO(YOLO_PATH)
    print(" YOLO cargado")
    print("Modelos listos.\n")

    gallery = cargar_galeria(clip_model, face_model)
    if not gallery.get_person_names():
        return

    os.makedirs(CARPETA_SALIDA, exist_ok=True)

    videos = [f for f in os.listdir(CARPETA_VIDEOS)
              if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))]
    if not videos:
        print(f"\n No hay vídeos en {CARPETA_VIDEOS}")
        return

    for v in videos:
        tramos_raw, cortes = procesar_video(
            os.path.join(CARPETA_VIDEOS, v),
            clip_model, face_model, yolo_model, gallery
        )
        tramos_final = {p: fusionar_tramos(tramos_raw[p], cortes) for p in tramos_raw}
        exportar_excel(tramos_final, v, CARPETA_SALIDA)

    print("\n" + "=" * 60)
    print("  Procesamiento completado")
    print("=" * 60)


if __name__ == "__main__":
    main()
