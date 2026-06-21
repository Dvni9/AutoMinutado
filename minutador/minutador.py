import cv2
import numpy as np
import pandas as pd
import os
from pathlib import Path
from tqdm import tqdm
from collections import deque
from ultralytics import YOLO

# Modelos OpenCV Face (descargados automáticamente)
SCRIPT_DIR = Path(__file__).parent
YUNET_PATH = str(SCRIPT_DIR / "yunet.onnx")
SFACE_PATH = str(SCRIPT_DIR / "sface.onnx")

class FaceWrapper:
    def __init__(self, bbox, embedding, det_score):
        self.bbox = bbox
        self.embedding = embedding
        self.det_score = det_score

class OpenCVFaceAnalysis:
    def __init__(self, det_size=(640, 640)):
        self.det_size = det_size
        self.detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", det_size)
        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")

    def get(self, img):
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        ok, faces = self.detector.detect(img)
        if not ok or faces is None:
            return []
        
        results = []
        for f in faces:
            bbox = f[0:4].astype(int)
            # El formato de Yunet es [x, y, w, h], el código usa [x1, y1, x2, y2]
            x1, y1, width, height = bbox
            bbox_xyxy = [x1, y1, x1 + width, y1 + height]
            
            score = f[-1]
            # Extraer embedding
            aligned_face = self.recognizer.alignCrop(img, f)
            embedding = self.recognizer.feature(aligned_face).flatten()
            
            results.append(FaceWrapper(bbox_xyxy, embedding, score))
        return results

CARPETA_ROSTROS = str(SCRIPT_DIR / "rostros")
CARPETA_VIDEOS = str(SCRIPT_DIR / "videos")
CARPETA_SALIDA = str(SCRIPT_DIR / "resultados")

UMBRAL_CONFIANZA = 0.42         
UMBRAL_ROPA = 0.78              
FRAMES_POR_SEG = 120            
DET_SIZE_NORMAL = (640, 640)
DET_SIZE_ALTA = (1280, 1280)
UMBRAL_CARA_PEQUENA = 0.03
UMBRAL_NITIDEZ = 20.0

MIN_SEG_SECONDS = 0.0            
MERGE_GAP_SECONDS = 0.5          

MAX_FRAMES_AUSENTE = 3           
MAX_FRAMES_TRACKING = 10
MAX_DIST_TRACKER = 0.25
VENTANA_VOTACION = 5
MIN_VOTOS_IDENTIDAD = 2          
MAX_FRAMES_SIN_CONFIRMAR = 120  

UMBRAL_CORTE_ESCENA = 35.0
BRILLO_OBJETIVO = 110
CLAHE_CLIP = 2.0
CLAHE_TILE = 8

# Memoria de tracks para propagación de identidad
memoria_tracks = {} # {track_id: {"nombre": str, "confianza": float, "frames_visto": int}}

def segundos_a_timecode(s):
    s = int(round(s))
    h = s // 3600
    m = (s % 3600) // 60
    s = s % 60
    return f"{h:02d}:{m:02d}:{s:02d}"

def tc_a_segundos(tc):
    h, m, s = tc.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)

def centro_bbox(b):
    x1, y1, x2, y2 = b
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def dist_norm(c1, c2, w, h):
    return (((c1[0] - c2[0]) / w) ** 2 + ((c1[1] - c2[1]) / h) ** 2) ** 0.5

def tamano_relativo_cara(bbox, W, H):
    x1, y1, x2, y2 = bbox
    return ((x2 - x1) * (y2 - y1)) / (W * H + 1e-6)

def necesita_alta_resolucion(caras, W, H):
    if not caras:
        return True
    for c in caras:
        if tamano_relativo_cara(c.bbox, W, H) < UMBRAL_CARA_PEQUENA:
            return True
    return False

def medir_nitidez(img, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    recorte = img[y1:y2, x1:x2]
    if recorte.size == 0:
        return 0.0
    gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gris, cv2.CV_64F).var())

def detectar_corte(frame_actual, frame_anterior):
    if frame_anterior is None:
        return False
    gris_actual = cv2.cvtColor(frame_actual, cv2.COLOR_BGR2GRAY)
    gris_anterior = cv2.cvtColor(frame_anterior, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gris_actual, gris_anterior)
    return float(np.mean(diff)) > UMBRAL_CORTE_ESCENA

def ajustar_iluminacion(frame):
    brillo_actual = np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if brillo_actual > 80:
        return frame
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    frame_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    brillo_nuevo = np.mean(cv2.cvtColor(frame_clahe, cv2.COLOR_BGR2GRAY))
    if brillo_nuevo < BRILLO_OBJETIVO:
        factor = min(BRILLO_OBJETIVO / (brillo_nuevo + 1e-6), 2.5)
        frame_clahe = np.clip(frame_clahe * factor, 0, 255).astype(np.uint8)
    return frame_clahe

def extraer_histograma_ropa(img, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    alto = y2 - y1
    y_ropa = y1 + int(alto * 0.4)
    recorte = img[y_ropa:y2, x1:x2]
    if recorte.size == 0:
        return None
    recorte = cv2.resize(recorte, (64, 64))
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [18], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256])
    hist = np.concatenate([hist_h, hist_s, hist_v]).flatten()
    norm = np.linalg.norm(hist)
    if norm < 1e-6:
        return None
    return hist / norm

def similitud_ropa(h1, h2):
    return float(np.dot(h1, h2))

def cargar_modelo_facial(det_size):
    # Ya no usamos insightface, usamos nuestro wrapper de OpenCV
    return OpenCVFaceAnalysis(det_size=det_size)

def cargar_rostros(modelo):
    print("\nCargando rostros y ropa de referencia...")
    base_cara = {}
    base_ropa = {}
    for d in Path(CARPETA_ROSTROS).iterdir():
        if not d.is_dir():
            continue
        embs_cara = []
        hists_ropa = []
        for imgp in d.glob("*.*"):
            img = cv2.imread(str(imgp))
            if img is None:
                continue
            caras = modelo.get(img)
            if not caras:
                continue
            cara = max(caras, key=lambda c: c.det_score)
            e = cara.embedding
            embs_cara.append(e / (np.linalg.norm(e) + 1e-6))
            h = extraer_histograma_ropa(img, cara.bbox)
            if h is not None:
                hists_ropa.append(h)
        if embs_cara:
            base_cara[d.name] = np.mean(embs_cara, axis=0)
            print(f"  OK {d.name}: {len(embs_cara)} foto(s) de cara")
        else:
            print(f"  ERROR {d.name}: no se detectaron caras")
            continue
        if hists_ropa:
            base_ropa[d.name] = hists_ropa
            print(f"       {d.name}: {len(hists_ropa)} perfil(es) de ropa")
        else:
            base_ropa[d.name] = []
    return base_cara, base_ropa

def identificar_cara(emb, base):
    emb = emb / (np.linalg.norm(emb) + 1e-6)
    mejor = "desconocido"
    best = -1
    for n, r in base.items():
        s = float(np.dot(emb, r))
        if s > best:
            best = s
            mejor = n
    return (mejor, best) if best >= UMBRAL_CONFIANZA else ("desconocido", best)

def identificar_ropa(hist, base_ropa, candidatos=None):
    if hist is None:
        return "desconocido", 0.0
    mejor = "desconocido"
    best = -1
    personajes = candidatos if candidatos else base_ropa.keys()
    for n in personajes:
        perfiles = base_ropa.get(n, [])
        if not perfiles:
            continue
        score = max(similitud_ropa(hist, p) for p in perfiles)
        if score > best:
            best = score
            mejor = n
    return (mejor, best) if best >= UMBRAL_ROPA else ("desconocido", best)

def resetear_estado(p, state):
    state["votos"][p].clear()
    state["track"][p] = 0
    state["sin_ver"][p] = 0
    state["ultima"][p] = None

def fusionar(segs):
    if not segs:
        return []
    segs = sorted(segs, key=lambda x: tc_a_segundos(x[0]))
    out = []
    ci, co, sc = segs[0][0], segs[0][1], [segs[0][2]]
    for i, o, s in segs[1:]:
        if tc_a_segundos(i) - tc_a_segundos(co) <= MERGE_GAP_SECONDS:
            co = o
            sc.append(s)
        else:
            dur = tc_a_segundos(co) - tc_a_segundos(ci)
            if dur >= MIN_SEG_SECONDS:
                out.append((ci, co, float(np.mean(sc))))
            ci, co, sc = i, o, [s]
    dur = tc_a_segundos(co) - tc_a_segundos(ci)
    if dur >= MIN_SEG_SECONDS:
        out.append((ci, co, float(np.mean(sc))))
    return out

def procesar_yolo_persona(frame_proc, bbox_yolo, base_cara, base_ropa, modelo_facial, solo_cara=False):
    """Identifica quién es la persona en el bbox.
    Si solo_cara=True, no usa ropa como fallback (para evitar falsos positivos)."""
    x1, y1, x2, y2 = [int(v) for v in bbox_yolo]
    alto = y2 - y1
    ancho = x2 - x1
    if alto < 20 or ancho < 20:
        return "desconocido", 0.0
    
    # Intentar reconocimiento facial en la mitad superior (zona de cara)
    y_cara_fin = y1 + int(alto * 0.5)  # Ampliamos zona de búsqueda de cara
    bbox_cara = (x1, y1, x2, y_cara_fin)
    nitidez = medir_nitidez(frame_proc, bbox_cara)
    if nitidez >= UMBRAL_NITIDEZ:
        recorte_cara = frame_proc[y1:y_cara_fin, x1:x2]
        if recorte_cara.size > 0:
            caras = modelo_facial.get(recorte_cara)
            if caras:
                cara = max(caras, key=lambda c: c.det_score)
                n, s = identificar_cara(cara.embedding, base_cara)
                if n != "desconocido":
                    return n, s
    
    # También intentar en el frame completo del bbox (para caras grandes)
    recorte_completo = frame_proc[y1:y2, x1:x2]
    if recorte_completo.size > 0:
        caras = modelo_facial.get(recorte_completo)
        if caras:
            cara = max(caras, key=lambda c: c.det_score)
            n, s = identificar_cara(cara.embedding, base_cara)
            if n != "desconocido":
                return n, s
    
    # Fallback a ropa solo si se permite
    if not solo_cara:
        hist = extraer_histograma_ropa(frame_proc, (x1, y1, x2, y2))
        n_ropa, s_ropa = identificar_ropa(hist, base_ropa)
        return n_ropa, s_ropa
    
    return "desconocido", 0.0

def procesar_video(path, modelo_normal, modelo_alta, modelo_yolo, base_cara, base_ropa):
    nombre_v = os.path.basename(path)
    print(f"\nProcesando: {nombre_v}")
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(round(fps / FRAMES_POR_SEG)))
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    personajes = list(base_cara.keys())
    # Estado por personaje para el minutado final
    state_minutado = {p: {"abierto": False, "inicio": None, "scores": [], "ultimo_f": -1} for p in personajes}
    segs = {p: [] for p in personajes}
    
    # Memoria local de este vídeo para IDs de YOLO
    # {track_id: {"nombre": str, "count": int, "scores": []}}
    track_id_map = {}
    
    frame_anterior = None
    f = 0
    pbar = tqdm(total=total_frames // stride + 1, desc="Analizando")

    while True:
        ok, frame = cap.read()
        if not ok: break
        if f % stride != 0:
            f += 1
            continue

        # Detección de cortes para resetear tracks si es necesario
        if detectar_corte(frame, frame_anterior):
            track_id_map = {} # Limpiamos memoria de IDs en cambio de escena
        frame_anterior = frame.copy()
        
        frame_proc = ajustar_iluminacion(frame)
        
        # 1. YOLO con Tracking (ByteTrack por defecto en v8+)
        results = modelo_yolo.track(frame_proc, persist=True, classes=[0], verbose=False)
        
        visible_este_frame = {p: False for p in personajes}
        scores_este_frame = {p: [] for p in personajes}

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for bbox, tid in zip(boxes, ids):
                if tid not in track_id_map:
                    track_id_map[tid] = {
                        "nombre": "desconocido",
                        "votos": {p: 0 for p in personajes},
                        "mejor_score": 0.0,
                        "total_votos": 0,
                        "ultimo_confirmado": 0,  # Frame en que se confirmó la identidad por última vez
                    }

                info_track = track_id_map[tid]
                
                # SIEMPRE intentamos identificar por cara en cada frame
                # Usamos solo_cara=True para el reconocimiento por cara (sin fallback de ropa)
                n, s = procesar_yolo_persona(frame_proc, bbox, base_cara, base_ropa, modelo_alta, solo_cara=True)
                
                if n != "desconocido":
                    # Voto por cara (alta fiabilidad)
                    info_track["votos"][n] += 1
                    info_track["total_votos"] += 1
                    if s > info_track["mejor_score"]:
                        info_track["mejor_score"] = s
                    info_track["ultimo_confirmado"] = f
                    
                    # Decidir identidad solo si tiene suficientes votos
                    max_votos = max(info_track["votos"].values())
                    total = info_track["total_votos"]
                    posibles = [p for p, v in info_track["votos"].items() if v == max_votos and v >= MIN_VOTOS_IDENTIDAD]
                    if posibles:
                        # Solo asignar si el ganador tiene mayoría clara (>50% de votos)
                        if max_votos / (total + 1e-6) > 0.5:
                            info_track["nombre"] = posibles[0]
                else:
                    # Si no reconocemos la cara, intentar con ropa como refuerzo
                    # pero SOLO si el track ya tiene una identidad confirmada por cara
                    if info_track["nombre"] != "desconocido":
                        hist = extraer_histograma_ropa(frame_proc, [int(v) for v in bbox])
                        n_ropa, s_ropa = identificar_ropa(hist, base_ropa, candidatos=[info_track["nombre"]])
                        if n_ropa == info_track["nombre"] and s_ropa >= UMBRAL_ROPA:
                            # Ropa confirma, mantenemos el track
                            info_track["ultimo_confirmado"] = f
                
                # Caducar identidad si hace mucho que no se confirma por cara
                if info_track["nombre"] != "desconocido" and (f - info_track["ultimo_confirmado"]) > MAX_FRAMES_SIN_CONFIRMAR:
                    info_track["nombre"] = "desconocido"
                    info_track["votos"] = {p: 0 for p in personajes}
                    info_track["total_votos"] = 0
                    info_track["mejor_score"] = 0.0

                # Si el track ya tiene nombre, lo marcamos como visible
                if info_track["nombre"] in personajes:
                    p_nom = info_track["nombre"]
                    visible_este_frame[p_nom] = True
                    scores_este_frame[p_nom].append(info_track["mejor_score"])

        # Actualizar intervalos de minutado
        for p in personajes:
            if visible_este_frame[p]:
                if not state_minutado[p]["abierto"]:
                    state_minutado[p]["abierto"] = True
                    state_minutado[p]["inicio"] = f
                    state_minutado[p]["scores"] = []
                state_minutado[p]["scores"].extend(scores_este_frame[p])
                state_minutado[p]["ultimo_f"] = f
            else:
                # Cerrar el tramo rápidamente si la persona ya no se ve
                if state_minutado[p]["abierto"] and (f - state_minutado[p]["ultimo_f"]) > (MAX_FRAMES_AUSENTE * stride):
                    fin_f = state_minutado[p]["ultimo_f"]
                    segs[p].append((
                        segundos_a_timecode(state_minutado[p]["inicio"] / fps),
                        segundos_a_timecode(fin_f / fps),
                        float(np.mean(state_minutado[p]["scores"])) if state_minutado[p]["scores"] else 0.0
                    ))
                    state_minutado[p]["abierto"] = False

        f += 1
        pbar.update(1)

    # Cerrar intervalos abiertos al final del vídeo
    for p in personajes:
        if state_minutado[p]["abierto"]:
            fin_f = state_minutado[p]["ultimo_f"]
            segs[p].append((
                segundos_a_timecode(state_minutado[p]["inicio"] / fps),
                segundos_a_timecode(fin_f / fps),
                float(np.mean(state_minutado[p]["scores"])) if state_minutado[p]["scores"] else 0.0
            ))

    cap.release()
    pbar.close()
    return segs

def main():
    print("Cargando modelos...")
    modelo_normal = cargar_modelo_facial(DET_SIZE_NORMAL)
    modelo_alta = cargar_modelo_facial(DET_SIZE_ALTA)
    print("Cargando YOLO...")
    modelo_yolo = YOLO(str(SCRIPT_DIR / "yolo11n.pt"))
    print("Modelos listos.")

    base_cara, base_ropa = cargar_rostros(modelo_normal)

    if not base_cara:
        print("\nERROR: No se encontraron rostros de referencia.")
        return

    videos = [f for f in os.listdir(CARPETA_VIDEOS)
              if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]

    if not videos:
        print("\nERROR: No hay videos en la carpeta videos.")
        return

    os.makedirs(CARPETA_SALIDA, exist_ok=True)

    for v in videos:
        segs = procesar_video(os.path.join(CARPETA_VIDEOS, v), modelo_normal, modelo_alta, modelo_yolo, base_cara, base_ropa)
        # Formato horizontal solicitado por el usuario
        final_data = {}
        max_rows = 0
        personajes_detectados = [p for p in base_cara.keys() if fusionar(segs[p])]

        if personajes_detectados:
            for p in personajes_detectados:
                intervalos = []
                for i, o, s in fusionar(segs[p]):
                    dur = tc_a_segundos(o) - tc_a_segundos(i)
                    if dur >= MIN_SEG_SECONDS:
                        intervalos.append((i, o))
                final_data[p] = intervalos
                max_rows = max(max_rows, len(intervalos))

            # Crear las filas para el DataFrame
            rows_list = []
            # Fila 1: Nombres de los personajes
            header_nombres = []
            for p in personajes_detectados:
                header_nombres.extend([p, ""])
            rows_list.append(header_nombres)

            # Filas de datos (timestamps)
            for idx in range(max_rows):
                current_row = []
                for p in personajes_detectados:
                    intervalos = final_data.get(p, [])
                    if idx < len(intervalos):
                        current_row.extend([intervalos[idx][0], intervalos[idx][1]])
                    else:
                        current_row.extend(["", ""])
                rows_list.append(current_row)

            df_final = pd.DataFrame(rows_list)
            out = os.path.join(CARPETA_SALIDA, os.path.splitext(v)[0] + "_minutado.xlsx")
            df_final.to_excel(out, index=False, header=False)
            print(f"\nExcel guardado en formato horizontal: {out}")
            print(df_final.to_string(index=False, header=False))
        else:
            print(f"\nNo se detectaron personajes en {v}")

if __name__ == "__main__":
    main()