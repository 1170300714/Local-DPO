# Mind the Generative Details: Direct Localized Detail Preference Optimization for Video Diffusion Models

[![CVPR 2026](https://img.shields.io/badge/CVPR-2026-blue.svg)](https://cvpr.thecvf.com/)
[![ArXiv](https://img.shields.io/badge/arXiv-2601.04068-b31b1b.svg)](https://arxiv.org/abs/2601.04068)
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://1170300714.github.io/LocalDPO/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-yellow)](https://huggingface.co/cszthuang/Local_DPO)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)


> **Implementación oficial en PyTorch de "Mind the Generative Details: Direct Localized Detail Preference Optimization for Video Diffusion Models" (CVPR 2026).**

## 📢 Noticias
- **[2026.05]** Hemos publicado el código de entrenamiento, el código de inferencia y los pesos lora preentrenados.
- **[2026.02]** ¡Nuestro artículo ha sido aceptado en **CVPR 2026**! 🎉

## Lista de Tareas (To-Do)

Estamos trabajando activamente en publicar todos los componentes de LocalDPO. ¡Estén atentos a las actualizaciones!

- ✅ **Publicar código de inferencia y datos de prueba**: Abrir el código de los scripts de inferencia y los datos de prueba.
- ✅ **Publicar checkpoints preentrenados**: Lanzamiento completo de los pesos ajustados (fine-tuned) de LocalDPO para CogvideoX-2B, CogvideoX-5B y Wan2.2-1.3B.
- ✅ **Publicar script de generación de videos corruptos**: Código para sintetizar videos corruptos localmente para construir pares de preferencia.
- ✅ **Publicar código de entrenamiento**: Pipeline de entrenamiento completo para LocalDPO.


## 📖 Resumen

Alinear los modelos de difusión de texto a video con las preferencias humanas es crucial para generar videos de alta calidad. Los métodos existentes de Optimización Directa de Preferencias (DPO) dependen del ranking de múltiples muestras y de modelos críticos específicos para la tarea, lo cual es ineficiente y a menudo produce una supervisión global ambigua. Para abordar estas limitaciones, proponemos **LocalDPO**, un nuevo marco de post-entrenamiento que construye pares de preferencia localizados a partir de videos reales y optimiza la alineación a nivel de región espacio-temporal. Diseñamos un pipeline automatizado para recopilar eficientemente datos de pares de preferencia que genera dichos pares con una sola inferencia por prompt, eliminando la necesidad de modelos críticos externos o anotación manual. Específicamente, tratamos los videos reales de alta calidad como muestras positivas y generamos las negativas correspondientes corrompiéndolos localmente con máscaras espacio-temporales aleatorias y restaurando únicamente las regiones enmascaradas utilizando el modelo base congelado. Durante el entrenamiento, introducimos una pérdida DPO consciente de la región que restringe el aprendizaje de preferencias a las áreas corruptas para una convergencia rápida. Los experimentos en Wan2.1 y CogVideoX demuestran que LocalDPO mejora consistentemente la fidelidad del video, la coherencia temporal y las puntuaciones de preferencia humana sobre otros enfoques de post-entrenamiento, estableciendo un paradigma más eficiente y detallado para la alineación de generadores de video.


## 🛠️ Instalación

### Requisitos Previos
- Python >= 3.10
- PyTorch == 2.2.0 

### Configuración Paso a Paso

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/1170300714/Local-DPO.git
   cd Local-DPO
   ```
2. **Crear un entorno de conda:**
   ```bash
    conda create -n localdpo python=3.10
    conda activate localdpo
   ```
3. **Instalar dependencias:**
   ```bash
    pip install -r requirements.txt
   ```

## 🚀 Inicio Rápido
Puedes seguir los siguientes pasos para ejecutar el código de inferencia:
1. Descarga los pesos base y los checkpoints preentrenados de CogVideoX-2B, CogVideoX-5B y Wan2.2-1.3B desde [aquí](https://huggingface.co/cszthuang/Local_DPO)

2. Luego, realiza la inferencia en los prompts de prueba preparados con los checkpoints preentrenados:
   ```bash
   bash local_launch.sh test_base \
      1 \ # número de gpus
      OUTPUT_DIR \
      49 \ # número de frames por video
      720 \ # altura
      1280 \ # ancho    
      1 \ # número de videos por prompt
      demo_data/prompt.json \ # archivo de prompts
      BASE_MODEL_PATH \ # la ruta a los pesos del modelo base
      TUNED_MODEL_PATH \ # la ruta a los pesos del modelo ajustado (lora)
   ```
3. También puedes realizar la inferencia con tus propios prompts reemplazando `demo_data/prompt.json` por el tuyo. Ten en cuenta que el archivo de prompts debe ser una lista JSON, con el formato específico siguiente: 
   ```json
   [
      {"long": "PROMPT1"},
      {"long": "PROMPT2"},
      ...
   ]
   ```


## 📚 Entrenamiento de Local DPO con Datos Personalizados
Puedes seguir los siguientes pasos para generar videos corruptos localmente y entrenar Local DPO con tus propios datos:
1. Prepara datos de videos reales personalizados y sus descripciones correspondientes, que se utilizarán para generar los datos corruptos. Los metadatos deben estar en un archivo JSONL, con el formato específico siguiente: 
   ```json
   {"video_path": "PATH_TO_VIDEO1", "description": "DESCRIPTION1 (CAPTION)", "vid": "VIDEO_ID1"},
   {"video_path": "PATH_TO_VIDEO2", "description": "DESCRIPTION2(CAPTION)", "vid": "VIDEO_ID2"},
   ...
   ```
2. Luego, genera el video corrupto a partir del video real con el modelo base:
   ```bash
   bash local_launch.sh generate_corrupted_video \
      1 \ # número de gpus
      OUTPUT_DIR \
      49 \ # número de frames por video
      720 \ # altura
      1280 \ # ancho    
      REAL_VIDEO_META_DATA \ # tus metadatos de video real
      BASE_MODEL_PATH \ # la ruta a los pesos del modelo base
   ```
   Los videos reales redimensionados, los videos generados y las máscaras 3D aleatorias se guardarán en `OUTPUT_DIR`. El nombre del prefijo de cada video corrupto y máscara 3D es el mismo que el nombre del video.
3. Crea los metadatos para el entrenamiento de Local DPO. Los metadatos deben ser un archivo JSONL, cuyo formato específico es el siguiente: 
   ```json
   {
      "height_win": "La altura de la muestra ganadora (int)", 
      "width_win": "El ancho de la muestra ganadora (int)", 
      "height_lose": "La altura de la muestra perdedora (int)", 
      "width_lose": "El ancho de la muestra perdedora (int)", 
      "fps_win": "Los fps de la muestra ganadora (int)", 
      "fps_lose": "Los fps de la muestra perdedora (int)", 
      "duration_win": "Los segundos totales de la muestra ganadora (float)", 
      "duration_lose": "Los segundos totales de la muestra perdedora (float)", 
      "pos_num_frames": "El número de frames en la muestra ganadora (int)", 
      "neg_num_frames": "El número de frames en la muestra perdedora (int)", 
      "pos_video_path": "La ruta de la muestra ganadora (str)", 
      "neg_video_path": "La ruta de la muestra perdedora (str)", 
      "mask": "La ruta de la máscara 3D generada de la muestra ganadora (str)", 
      "yita": "La intensidad del ruido de inversión (float)", 
      "gen_caption": "descripción del video (str)"
   },
   {...},
   {...},
   ...
   ```
4. Entrenar el modelo:
   ```bash
   bash local_launch.sh train_base \
      1 \ # número de gpus
      OUTPUT_DIR \
      META_DATA_PATH \ # tus metadatos
      BASE_MODEL_PATH \ # la ruta a los pesos del modelo base
   ```
## 📝 Citación
Si nuestro trabajo inspira tu investigación o alguna parte del código es útil para tu trabajo, por favor cita nuestro artículo:
```bibtex
@article{huang2026mind,
  title={Mind the Generative Details: Direct Localized Detail Preference Optimization for Video Diffusion Models},
  author={Huang, Zitong and Zhang, Kaidong and Ding, Yukang and Gao, Chao and Ding, Rui and Chen, Ying and Zuo, Wangmeng},
  journal={arXiv preprint arXiv:2601.04068},
  year={2026}
}
```


## Contacto
Si tienes alguna pregunta, por favor contáctanos a través de:
- 1017141005@qq.com
- richu@mail.ustc.edu.cn

## 🙏 Agradecimientos
Esta base de código se construye sobre varios excelentes proyectos de código abierto:
 - [diffusers](https://github.com/huggingface/diffusers)
 - [cogvideoX](https://github.com/zai-org/CogVideo)
 - [Wan2.1](https://github.com/Wan-Video/Wan2.1)
