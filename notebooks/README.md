# Notebooks

Análisis exploratorio y figuras del final. El procesamiento pesado está en `codigo/` y se corre con `python codigo/main.py`; los notebooks leen sus resultados (`resultados/final/`) o procesan pocos registros para mirar la señal.

| Notebook | Responsable | Qué muestra |
| --- | --- | --- |
| `01_EDA.ipynb` | Sofi | Señales de ECG en FA, ritmo sinusal y aleteo; espectro (Welch); elección del canal; justificación del preprocesado |
| `02_wavelet.ipynb` | Pili | Prototipo de la SWT (db5, 6 niveles) sobre un registro; detalles d4 y d5 en FA contra sinusal |
| `03_resultados.ipynb` | Juani | Ventanas por clase, features por clase y comparación de los tres modelos |

## Cómo usarlos

Abrir Jupyter desde la carpeta principal del repo (no desde `notebooks/`), así las rutas relativas de `config.py` funcionan:

```bash
jupyter lab
```

Primera celda de cada notebook, para poder importar los módulos de `codigo/`:

```python
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, "codigo")
import config, comun
```

Antes de hacer commit, reiniciar el kernel y correr todo de nuevo (Kernel → Restart & Run All), así las salidas quedan en orden y reproducibles.
