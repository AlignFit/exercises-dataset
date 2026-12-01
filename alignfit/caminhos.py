"""Caminhos do projeto, independentes do sistema operacional e da pasta
de onde o script é executado."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

DADOS = RAIZ / "dados"
MODELOS = RAIZ / "modelos"
VIDEOS = RAIZ / "videos"
YOLO_POSE = RAIZ / "yolo" / "yolov8n-pose.pt"

# Base usada no treino dos modelos atuais (Seção 7 do TCC).
# dados/base-v3.csv (v2 + 30 vídeos de elevação lateral) fica guardada
# para experimentos; ver experimentos/otimizacao/antes_depois_base_v3.py.
# base-v4.csv = v2 + 40 vídeos corretos de pessoas externas (ext01…ext51),
# cada uma com o próprio id em "pessoa". Os 10 vídeos de "teste real"
# (ext01-03, ext24-30) ficam fora de qualquer treino.
BASE_TREINO = DADOS / "base-v4.csv"

# Modelos gerados pelo pipeline e consumidos pela produção (iac-infra)
MODELO_EXERCICIO = MODELOS / "classificador-exercicio.pkl"


def modelo_execucao(exercicio: str) -> Path:
    """Ex.: 'elevacao_lateral' -> modelos/execucao-elevacao-lateral.pkl"""
    return MODELOS / f"execucao-{exercicio.replace('_', '-')}.pkl"
