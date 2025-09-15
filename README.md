# Reto del Titanic — Machine Learning con Fairness e Interpretabilidad

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)](https://scikit-learn.org/stable/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-brightgreen.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Made with Jupyter](https://img.shields.io/badge/Made%20with-Jupyter-orange?logo=jupyter)](https://jupyter.org/)

Proyecto final de la materia **TC3006C — Inteligencia Artificial Avanzada para la Ciencia de Datos** del Tecnológico de Monterrey. El objetivo es analizar el dataset del Titanic para identificar los factores que determinaron la supervivencia de los pasajeros, con énfasis en **interpretabilidad** y **fairness**.

---

## Equipo

**Equipo 5 — TC3006c.101**
Tecnológico de Monterrey, Monterrey, México — Agosto–Septiembre 2025

| Nombre | Matrícula |
|---|---|
| Luis Gerardo Juárez García | A00836928 |
| Fernanda Vasquez | A00837146 |
| Julio César Madrigal John | A01737106 |
| Joseph Elí Pulido | A01831526 |
| Sergio David Laverde | A01831525 |

---

## Descripción del Proyecto

El hundimiento del Titanic (abril de 1912) dejó más de 1,500 muertos. Las probabilidades de sobrevivir dependieron fuertemente del género, la edad y la clase social: una mujer de primera clase tenía más del 70% de probabilidades de sobrevivir, mientras que un hombre de tercera clase apenas alcanzaba el 19%.

Este trabajo responde a cuatro preguntas de investigación:

- **RQ1**: ¿Qué variables fueron más determinantes para la supervivencia?
- **RQ2**: ¿Cómo se manifiestan los sesgos sociales en los patrones de supervivencia?
- **RQ3**: ¿Qué trade-offs existen entre accuracy y fairness en este contexto?
- **RQ4**: ¿Qué lecciones podemos extraer para sistemas de decisión modernos basados en IA?

---

## Resultados Principales

Se compararon cinco modelos supervisados con validación cruzada estratificada (StratifiedKFold, k=5):

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** ⭐ | **0.827** | 0.831 | 0.730 | **0.777** | **0.889** |
| Neural Network | 0.827 | 0.841 | 0.716 | 0.774 | 0.873 |
| XGBoost | 0.810 | 0.823 | 0.689 | 0.750 | 0.880 |
| Regresión Logística | 0.804 | 0.741 | 0.811 | 0.774 | 0.863 |
| SVM | 0.807 | 0.831 | 0.625 | 0.712 | — |

**Random Forest** fue seleccionado como modelo final por su balance entre rendimiento (ROC-AUC = 0.889), interpretabilidad y estabilidad.

**Variables más influyentes** (SHAP + Permutation Importance): `Sex_male`, `Pclass_3`, `Age`, `FamilySize`, `CabinKnown`, `Title`.

**Hallazgos de fairness**: Se evidenciaron disparidades significativas de género y clase. Ser mujer, niño o pasajero de primera clase aumentó la probabilidad de sobrevivir. Los modelos más precisos tienden a reproducir estos sesgos históricos, por lo que se aplicaron estrategias de mitigación (reweighting y ajuste de umbrales diferenciados).

---

## Estructura del Repositorio

```
titanic-ml-project/
├── README.md                        # Este archivo
├── requirements.txt                 # Dependencias del proyecto
├── LICENSE
├── data/
│   ├── Titanic-Dataset.csv          # Dataset original (891 pasajeros, 12 variables)
│   ├── processed.csv                # Dataset preprocesado listo para modelar
│   ├── dashboard.csv                # Dataset adaptado para el dashboard
│   └── README.md                    # Documentación del dataset
├── notebooks/
│   ├── 01_EDA.ipynb                 # Análisis Exploratorio de Datos
│   ├── 02_Preprocessing.ipynb       # Pipeline de preprocesamiento e imputación
│   ├── 03_Modeling_and_             # Modelado, evaluación e interpretabilidad
│   │   Interpretability.ipynb       # (SHAP, feature importance, curvas ROC)
│   └── 05_Fairness.ipynb            # Análisis de fairness y mitigación de sesgos
├── models/
│   └── best_model.py                # Implementación del modelo final (Random Forest)
├── results/
│   ├── metrics.json                 # Métricas de todos los modelos
│   ├── conf_matrix.png              # Matriz de confusión del modelo final
│   ├── shap_summary.png             # Resumen global de valores SHAP
│   ├── shap_waterfall.png           # Explicación local (waterfall SHAP)
│   ├── importance_gini.png          # Importancia por Gini
│   ├── importance_permut.png        # Importancia por permutación
│   ├── fairness.png                 # Métricas de fairness por subgrupo
│   ├── fairness_plot.png            # Visualización de disparidades
│   ├── corr.png                     # Matriz de correlación (Phi-K)
│   ├── Edad_dist.png                # Distribución de edad antes/después de imputación
│   └── supervivencia_genero_clase.png  # Tasa de supervivencia por género y clase
├── paper/
│   ├── Entrega Final.tex            # Manuscrito LaTeX (formato IEEEtran)
│   ├── Entrega Final.pdf            # Paper compilado
│   ├── main.tex                     # Versión alternativa del manuscrito
│   └── references.bib               # Referencias bibliográficas
├── presentation/
│   └── Presentación Titanic (2).pdf # Presentación final del proyecto
└── dashboard/
    └── dashboard.py                 # Dashboard interactivo en Streamlit
```

---

## Metodología

### Preprocesamiento e Ingeniería de Features

- **Imputación de Age**: KNNImputer agrupado por `Title × Pclass` (mejora AUC vs. mediana global)
- **Imputación de Cabin**: transformada en variable binaria `CabinKnown`
- **Imputación de Embarked**: moda ("S")
- **Features derivadas**: `FamilySize`, `Title` (extraído de `Name`), `IsAlone`, `FareAboveMedian`
- **Partición**: 80% entrenamiento / 20% prueba con muestreo estratificado

### Interpretabilidad

- SHAP (global y local) para cuantificar el impacto de cada variable
- Importancia por Gini y por permutación en Random Forest/XGBoost
- Odds ratios en Regresión Logística

### Fairness

Métricas evaluadas sobre atributos protegidos (`Sex`, `Pclass` y su intersección):
- **Demographic Parity Difference**
- **Equal Opportunity Difference**
- **Equalized Odds**

Estrategias de mitigación aplicadas: reweighting de instancias y ajuste de umbrales diferenciados por subgrupo.

---

## Instalación y Uso

```bash
# Clonar el repositorio
git clone https://github.com/<usuario>/titanic-ml-project.git
cd titanic-ml-project

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar el dashboard
streamlit run dashboard/dashboard.py
```

Los notebooks deben ejecutarse en orden (01 → 02 → 03 → 05). El dataset original se encuentra en `data/Titanic-Dataset.csv`.

---

## Tecnologías Utilizadas

| Categoría | Librerías |
|---|---|
| Análisis de datos | `pandas`, `numpy` |
| Visualización | `matplotlib`, `seaborn` |
| Machine Learning | `scikit-learn` |
| Boosting | `xgboost`, `lightgbm` |
| Interpretabilidad | `shap` |
| Fairness | `fairlearn` |
| Dashboard | `streamlit` |

---

## Paper

El paper completo está disponible en [`paper/Entrega Final.pdf`](paper/Entrega%20Final.pdf). Fue redactado en formato IEEEtran y cubre análisis exploratorio, metodología, resultados, análisis de fairness y discusión ética.

---

## Licencia

Distribuido bajo la licencia MIT. Ver [`LICENSE`](LICENSE) para más detalles.
