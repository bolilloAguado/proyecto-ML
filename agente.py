import os
from dotenv import load_dotenv
from typing import Any

import pandas as pd
from groq import Groq

load_dotenv()


def _local_explanation(prediction: Any) -> str:
    """Give a biological interpretation without exposing model internals or measurements."""
    species_explanations = {
        "setosa": (
            "Corresponde probablemente a Iris setosa, una especie que suele presentar "
            "flores pequeñas y compactas, con pétalos cortos y una estructura floral "
            "diferenciada de las otras especies del conjunto."
        ),
        "versicolor": (
            "Corresponde probablemente a Iris versicolor, una especie con características "
            "florales intermedias entre I. setosa e I. virginica. Esta posición intermedia "
            "es común en sus rasgos morfológicos."
        ),
        "virginica": (
            "Corresponde probablemente a Iris virginica, una especie que suele desarrollar "
            "flores más grandes y robustas, con pétalos y sépalos de mayor tamaño que los "
            "de I. setosa."
        ),
    }
    explanation = species_explanations.get(str(prediction).lower())
    if explanation:
        return explanation + " La identificación es una inferencia del modelo y no sustituye una observación botánica."
    return (
        f"La clasificación corresponde a «{prediction}», pero no hay suficiente contexto "
        "taxonómico para ofrecer una interpretación biológica responsable de esa categoría."
    )


def explain_prediction(model: Any, features: list[str], values: list[float], prediction: Any,
                       confidence: float | None = None) -> str:
    """Explain a prediction biologically with Groq when configured, otherwise use a fallback."""
    fallback = _local_explanation(prediction)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return fallback

    prompt = (
        "Explica en español y en 2 o 3 frases la clasificación biológica de una planta. "
        f"La categoría predicha es «{prediction}». Describe su significado taxonómico y "
        "sus rasgos morfológicos generales conocidos. No menciones valores de entrada, "
        "umbrales, vecinos, probabilidades ni el funcionamiento del algoritmo. "
        "Si la categoría no corresponde a una especie de Iris conocida, reconoce que falta "
        "contexto biológico en lugar de inventar una explicación."
    )
    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "Eres un asistente de aprendizaje automático claro y preciso."},
                {"role": "user", "content": prompt},
            ],
            model="openai/gpt-oss-120b",
            temperature=0.2,
            max_tokens=220,
        )
        return response.choices[0].message.content.strip() or fallback
    except Exception:
        return fallback