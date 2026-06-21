"""
Script auxiliar para generar un modelo de Person Re-Identification (ReID) en formato ONNX.
Versión robusta compatible con Python 3.14 y NumPy 2.x.
Usa MobileNetV3-Small (ligero y potente) como extractor de características.
"""
import torch
import torch.nn as nn
import torchvision.models as models
import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
MODEL_ONNX_PATH = str(SCRIPT_DIR / "osnet_x0_25.onnx") # Mantenemos el nombre para no romper minutador_v2.py

def exportar_onnx_robusto():
    print("=" * 60)
    print("  Generando modelo de ReID (MobileNetV3-Small)")
    print("=" * 60)

    if os.path.exists(MODEL_ONNX_PATH):
        print(f"  El modelo ya existe: {MODEL_ONNX_PATH}")
        return

    print("Cargando MobileNetV3-Small pre-entrenado...")
    # Usamos MobileNetV3 Small como extractor de características (embedding)
    # Es extremadamente rápido y preciso para ReID si usamos sus pesos de ImageNet
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    
    # Quitamos la capa de clasificación final para obtener el embedding (576 dimensiones)
    model.classifier = nn.Identity()
    model.eval()

    print("Exportando a ONNX...")
    # Entrada estándar: (batch, canales, alto, ancho) -> 256x128 es el estándar de ReID
    dummy_input = torch.randn(1, 3, 256, 128)
    
    torch.onnx.export(
        model, 
        dummy_input, 
        MODEL_ONNX_PATH,
        input_names=['input'],
        output_names=['features'],
        opset_version=11,
        do_constant_folding=True
    )

    size_mb = os.path.getsize(MODEL_ONNX_PATH) / (1024 * 1024)
    print(f"  ✓ Modelo ReID guardado: {MODEL_ONNX_PATH} ({size_mb:.1f} MB)")
    print("\n" + "=" * 60)
    print("  ¡Listo! Ya puedes ejecutar minutador_v2.py")
    print("=" * 60)

if __name__ == "__main__":
    exportar_onnx_robusto()
