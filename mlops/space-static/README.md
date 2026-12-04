---
title: LAPI Tunisie
emoji: 🚗
colorFrom: red
colorTo: gray
sdk: static
pinned: false
short_description: Lecture des plaques tunisiennes dans le navigateur
---

# LAPI Tunisie

Lecture automatique des plaques d'immatriculation tunisiennes, **dans le navigateur** : les trois modèles tournent avec ONNX Runtime Web, et la photo n'est envoyée à aucun serveur.

- YOLO11s (COCO) trouve les véhicules ;
- YOLO11n, entraîné sur 1 404 photos tunisiennes, trouve la plaque dans chaque véhicule ;
- un CRNN entraîné pour ce projet lit les caractères, puis les règles du format tunisien valident la lecture.

Les modèles sont la version `champion` de
[`Chakster/lapi-tunisie-plate-detector`](https://huggingface.co/Chakster/lapi-tunisie-plate-detector) et
[`Chakster/lapi-tunisie-crnn`](https://huggingface.co/Chakster/lapi-tunisie-crnn), convertis en ONNX.
Code et mode vidéo : [github.com/Chaksterr/LAPI-Tunisie](https://github.com/Chaksterr/LAPI-Tunisie).
