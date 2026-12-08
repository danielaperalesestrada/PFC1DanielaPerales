# Benchmark: QGS vs. VCR-GauS en DTU

## 1. Descripción del proyecto

Este proyecto compara dos métodos de reconstrucción geométrica basados en *Gaussian Splatting*:

- **QGS (Quadratic Gaussian Splatting, ICCV 2025):** utiliza primitivas geométricas cuadráticas de segundo orden para representar superficies.
- **VCR-GauS (NeurIPS 2024):** utiliza Gaussianas 3D e incorpora un regularizador de profundidad y normales consistente entre múltiples vistas.

El objetivo es comparar la calidad geométrica de las superficies reconstruidas mediante métricas de distancia entre la reconstrucción y una geometría de referencia (*ground truth*).

Los experimentos se realizan sobre el conjunto de datos **DTU**, utilizando diez escenas:

`scan24`, `scan37`, `scan40`, `scan55`, `scan63`, `scan65`, `scan69`, `scan83`, `scan97` y `scan105`.

Además, se documentan las correcciones aplicadas a la implementación de VCR-GauS para conseguir un entrenamiento estable en el entorno utilizado.

---

## 2. Resultados principales y hallazgos

### 2.1. Calidad geométrica

- **QGS** demuestra una superioridad geométrica consistente: obtiene un menor error de Chamfer (*Overall*) en las diez escenas evaluadas, con una reducción media aproximada del **26 %** respecto a VCR-GauS.
- QGS obtiene mejores resultados en **Completeness** en las diez escenas y en **Accuracy** en nueve de las diez escenas.

![Comparación geométrica y mapas de distancia](results/figures/geometric_comparison_scan65.png)
*Figura: Mapas de calor del error geométrico en la escena 65. La fila central muestra el Accuracy (D2S: distancia de la reconstrucción al Ground Truth) y la fila inferior el Completeness (S2D: distancia del Ground Truth a la reconstrucción). QGS (centro) presenta errores notablemente menores y más uniformes (tonos oscuros) en comparación con VCR-GauS (derecha), especialmente en las zonas de alta curvatura y oclusión del cráneo.*

### 2.2. Calidad visual

- **VCR-GauS** prioriza el fotorrealismo y obtiene mejores métricas de renderizado (**PSNR** y **SSIM**).
- Esto se atribuye a que preserva microtexturas, como poros y rugosidad, aunque puede generar superficies geométricamente más ruidosas.

![Comparación de error RGB y calidad visual](results/figures/photometric_complete_comparison.png)
*Figura: Comparación de la calidad visual y mapas de error RGB en la escena 65. La fila superior muestra los renders (Ground Truth, QGS y VCR-GauS) sobre fondo negro. La fila inferior muestra el error absoluto RGB píxel a píxel. VCR-GauS (Mean Error: 3.12) supera a QGS (Mean Error: 3.44) al preservar mejor las microtexturas y el sombreado del hueso, lo que explica su superioridad en las métricas PSNR y SSIM.*

### 2.3. Eficiencia y uso de memoria

- Ambos métodos requieren un tiempo de optimización similar, de aproximadamente **3 a 4 horas**.
- VCR-GauS utiliza hasta aproximadamente **7.6 GB** de memoria GPU, por lo que se acerca al límite de una GPU de 8 GB.
- QGS utiliza aproximadamente **3.0 a 3.6 GB**, por lo que funciona con mayor holgura en el hardware empleado.

### 2.4. Análisis del artefacto cian en VCR-GauS

Durante la extracción de mallas de VCR-GauS se detectó un artefacto de color cian.

El análisis realizado indicó que el conjunto de datos DTU representa el fondo (la mesa del laboratorio) mediante un **canal alfa**. La implementación de VCR-GauS no filtraba adecuadamente dicho canal durante el procesamiento del color. Como consecuencia, algunos valores podían superar el rango esperado y, al convertirse a `uint8` sin aplicar un recorte previo, se producía un desbordamiento modular (*overflow*).

Se implementó una variante denominada `clamped`, que limita los valores de color al rango válido y soluciona el artefacto visual sin alterar la geometría de la malla.

![Comparación del artefacto cian en VCR-GauS](results/figures/vcr_cian_comparison.png)
*Figura: Comparación de la malla extraída. A la izquierda, la implementación original de VCR-GauS muestra el artefacto cian por desbordamiento de color. A la derecha, la variante `clamped` corrige el color manteniendo la misma geometría.*

---

## 3. Requisitos

### 3.1. Entorno de software

Los experimentos se realizaron en el siguiente entorno:

| Componente | QGS | VCR-GauS |
|---|---:|---:|
| Sistema operativo | Linux | Linux |
| Python | 3.9.19 | 3.10.22 |
| PyTorch | 2.2.2 | 2.0.1 |
| Torchvision | 0.17.2 | 0.15.2 |
| CUDA | 12.1 | 11.8 |
| GCC | 12 | 11 |

### 3.2. Hardware

- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU.
- **Memoria de GPU:** 8 GB.
- **Gestor de entornos:** Conda.

> Cada método requiere un entorno independiente debido a las diferencias entre sus versiones de PyTorch y CUDA.

---

## 4. Estructura del proyecto

```text
PFC1DanielaPerales/
├── QGS/                         # Repositorio de QGS (submódulo)
├── VCR-GauS/                    # Repositorio de VCR-GauS (submódulo)
├── configs/
│   ├── qgs/                     # Configuraciones YAML para QGS
│   └── vcr_gaus/                # Configuraciones YAML para VCR-GauS
├── scripts/
│   ├── training/                # Scripts de entrenamiento individuales
│   ├── evaluation/              # Evaluación geométrica común
│   ├── photometric/             # Renderizado y métricas PSNR/SSIM
│   └── analysis/                # Análisis, tablas LaTeX y utilidades
├── environments/                # Archivos environment.yml y guías
├── patches/                     # Parches aplicados a VCR-GauS
├── results/
│   ├── dtu/                     # Métricas geométricas por escena (JSON)
│   ├── photometric/             # Métricas fotométricas por escena (JSON)
│   ├── metrics/                 # Resúmenes en CSV
│   ├── efficiency/              # Monitorización de GPU (tiempo/memoria)
│   └── figures/                 # Gráficas comparativas
├── docs/                        # Documentación adicional
├── datasets/                    # Datos locales (no incluidos en Git)
├── outputs/                     # Entrenamientos y mallas (no incluidos en Git)
├── .gitignore
├── .gitmodules
└── README.md
```

---

## 5. Instalación

### 5.1. Clonar el repositorio

```bash
git clone --recurse-submodules https://github.com/danielaperalesestrada/PFC1DanielaPerales.git
cd PFC1DanielaPerales
```

La opción `--recurse-submodules` permite inicializar los repositorios de QGS y VCR-GauS.

### 5.2. Preparar el entorno de QGS

Crear y activar el entorno:

```bash
conda env create -f environments/qgs/environment.yml
conda activate QGS
```

Después, seguir las instrucciones de instalación y compilación de:

`environments/qgs/README.md`

### 5.3. Preparar el entorno de VCR-GauS

Crear y activar el entorno:

```bash
conda env create -f environments/vcr_gaus/environment.yml
conda activate vcr
```

Después, seguir las instrucciones de instalación y compilación de:

`environments/vcr_gaus/README.md`

---

## 6. Conjunto de datos DTU

El experimento utiliza dos componentes del conjunto de datos DTU.

### 6.1. Datos de entrenamiento

El escaneo seleccionado debe estar disponible en:

```text
datasets/dtu/DTU/scanXX/images/
```

También deben encontrarse disponibles las máscaras correspondientes a las imágenes.

### 6.2. Datos de referencia (*ground truth*)

Los archivos de referencia utilizados para la evaluación se organizan bajo:

```text
datasets/dtu_gt/dtu-sample/SampleSet/MVS_Data/
```

Entre los archivos de referencia utilizados se encuentran:

- `stlXXX_total.ply`
- `ObsMaskXX_10.mat`
- `PlaneXX.mat`

Estos datos incluyen la geometría de referencia (`Points`) y las máscaras de observabilidad (`ObsMask`) necesarias para la evaluación.

> Los directorios `datasets/` y `outputs/` contienen datos locales y resultados de ejecución; no se incluyen en Git.

---

## 7. Ejecución de los experimentos

### 7.1. Ejecutar una escena completa

Desde la carpeta raíz del proyecto:

```bash
bash scripts/run_scene.sh 65
```

El script ejecuta el flujo completo para la escena indicada.

Requiere los entornos Conda `QGS`, `vcr` y `geowizard` en `ENVS_DIR`. Por defecto, esta variable apunta a:

```text
/media/daniela/Archivos/conda/envs
```

También requiere que los datos de entrenamiento y referencia estén disponibles en las rutas indicadas en la sección anterior.

#### Opciones de ejecución

- **Simular la ejecución sin lanzar los procesos:**

  ```bash
  DRY_RUN=1 bash scripts/run_scene.sh 65
  ```

  `DRY_RUN=1` muestra los comandos que se ejecutarían, sin iniciar los entrenamientos.

- **Conservar los checkpoints intermedios de VCR-GauS:**

  ```bash
  CLEAN_CKPT=0 bash scripts/run_scene.sh 65
  ```

  `CLEAN_CKPT=0` evita que se eliminen los checkpoints intermedios.

#### Reanudar una ejecución

Si el proceso se interrumpe, se puede volver a lanzar el mismo comando para continuar desde la última fase terminada.

Si un entrenamiento quedó a medias, el script abortará. En ese caso, se debe revisar la carpeta de salida correspondiente y decidir si es necesario moverla o limpiarla antes de volver a ejecutar.

> **Nota sobre escenas de 64 vistas:** para escenas como `scan83`, `scan97` y `scan105`, se recomienda ejecutar VCR-GauS con los datos en CPU para evitar errores de memoria insuficiente (*OOM*) en GPU de 8 GB:
>
> ```bash
> VCR_DATA_DEVICE=cpu bash scripts/run_scene.sh 83
> ```

### 7.2. Entrenamiento individual de QGS

Activar el entorno:

```bash
conda activate QGS
```

Ejecutar el entrenamiento:

```bash
bash scripts/training/train_qgs.sh
```

Por defecto, se utiliza `scan24`. Para seleccionar otra escena, por ejemplo `scan105`:

```bash
SCAN_ID=105 bash scripts/training/train_qgs.sh
```

### 7.3. Entrenamiento individual de VCR-GauS

Activar el entorno:

```bash
conda activate vcr
```

Ejecutar el entrenamiento:

```bash
bash scripts/training/train_vcr_gaus.sh
```

Por defecto, se utiliza `scan24`. Para seleccionar otra escena, por ejemplo `scan105`:

```bash
SCAN_ID=105 bash scripts/training/train_vcr_gaus.sh
```

---

## 8. Evaluación geométrica y fotométrica

La evaluación geométrica se organiza en dos etapas principales: el filtrado común de las mallas y el cálculo de métricas. Después, se pueden generar las comparaciones y visualizaciones.

### 8.1. Filtrado con una máscara común

```bash
python scripts/evaluation/evaluate_common.py \
    --method both \
    --scan-id XX
```

Esta etapa aplica un criterio de filtrado común a las mallas de ambos métodos para que la comparación sea consistente.

### 8.2. Cálculo de métricas geométricas

```bash
python scripts/evaluation/evaluate_metrics.py \
    --method both \
    --density 0.2 \
    --patch 60 \
    --max-dist 20 \
    --seed 42 \
    --workers 4 \
    --scan-id XX
```

### 8.3. Comparación de resultados

```bash
python scripts/analysis/compare_metrics.py --scan-id XX
```

### 8.4. Generación de gráficas

```bash
python scripts/analysis/visualize_results.py --scan-id XX
```

---

## 9. Observaciones de ejecución y correcciones

### 9.1. Correcciones aplicadas a VCR-GauS

Se modificaron tres archivos de la implementación original para conseguir una ejecución estable:

- `python_scripts/run_base.py`
- `scene/dataset_readers.py`
- `trainer.py`

El parche con las modificaciones se encuentra en:

```text
patches/vcr_gaus/vcr_gaus_fixes.patch
```

---

## 10. Referencias

1. Zhang et al. (2025). *Quadratic Gaussian Splatting: High Quality Surface Reconstruction with Second-order Geometric Primitives*. ICCV.
2. Chen et al. (2024). *VCR-GauS: View Consistent Depth-Normal Regularizer for Gaussian Surface Reconstruction*. NeurIPS.
3. Jensen et al. (2014). *Large Scale Multi-view Stereopsis Evaluation*. CVPR.
