import os
import sys
from pathlib import Path

MLOPS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MLOPS))                   # serving.app
sys.path.insert(0, str(MLOPS / "pipeline"))      # common, gate
sys.path.insert(0, str(MLOPS.parent))            # anpr (la démo)

# Pendant les tests : aucune métrique envoyée à Datadog, modèles locaux (../models).
# Une variable déjà présente (même vide) n'est pas remplacée par mlops/.env.
os.environ["DD_API_KEY"] = ""
os.environ["LAPI_MODEL_SOURCE"] = "local"
os.environ["LAPI_ENV"] = "test"
