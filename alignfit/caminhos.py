"""Caminhos do projeto, independentes do sistema operacional e da pasta
de onde o script é executado."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

DADOS = RAIZ / "dados"
MODELOS = RAIZ / "modelos"
VIDEOS = RAIZ / "videos"
YOLO_POSE = RAIZ / "yolo" / "yolov8n-pose.pt"

# Base usada no treino dos modelos atuais: base v2 (Seção 7) + 30 vídeos
# de elevação lateral gravados em 26/11/2026 (paulo, sessões S07–S10)
BASE_TREINO = DADOS / "base-v3.csv"

# Modelos gerados pelo pipeline e consumidos pela produção (iac-infra)
MODELO_EXERCICIO = MODELOS / "classificador-exercicio.pkl"


def modelo_execucao(exercicio: str) -> Path:
    """Ex.: 'elevacao_lateral' -> modelos/execucao-elevacao-lateral.pkl"""
    return MODELOS / f"execucao-{exercicio.replace('_', '-')}.pkl"
