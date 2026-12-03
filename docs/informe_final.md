# SafeRoute | Informe final del proyecto Capstone

**Samsung Innovation Campus 2026 — Curso de Inteligencia Artificial**  
**Título:** Sistema inteligente de detección temprana de distracciones  
**Equipo:** SafeRoute  
**Integrantes:** Eduardo Vega, Nicolás Vega y Juan Velásquez  
**Fecha:** 03/12/2026  
**Estado:** borrador de trabajo; actualizar tras cada ejecución verificada. No constituye el informe final aprobado.

## 1. Introducción

### 1.1. Antecedentes
La distracción al volante es un problema de seguridad vial que también afecta al transporte profesional de carga y pasajeros. Las actividades que apartan la atención de la conducción, como manipular un teléfono o los controles de la cabina, motivaron nuestro proyecto. SafeRoute estudia si un modelo de visión por computadora puede reconocer comportamientos potencialmente distractores a partir de imágenes de una cámara.

### 1.2. Motivación y objetivo
Buscamos desarrollar y evaluar un prototipo de asistencia preventiva que clasifique diez comportamientos del conductor. La pregunta de diseño es cómo detectar posibles distracciones con una cámara sin saturar al conductor con alertas. El proyecto corresponde al caso PJ1 del curso. El plan de acción fijó una meta superior al 85% de accuracy y F1 general en datos no vistos; es un objetivo, no un resultado alcanzado. El modelo no diagnostica fatiga ni certifica una conducción segura.

### 1.3. Integrantes y asignación de roles
| Integrante | Rol y aporte verificable |
|---|---|
| Eduardo Vega | Pendiente de confirmación del equipo |
| Nicolás Vega | Pendiente de confirmación del equipo |
| Juan Velásquez | Pendiente de confirmación del equipo |

El plan de acción identifica a los tres integrantes, pero no detalla sus responsabilidades individuales. No se asignan aportes sin confirmación.

### 1.4. Cronograma e hitos
El tablero [Trello SafeRoute](https://trello.com/b/YIgCoG9o/saferoute-capstone-sic-2026) contiene 30 hitos maestros, tareas técnicas y una ruta crítica para la presentación del 3 de diciembre a las 18:00. Al inicio de esta fase se habían completado formalmente SR-01 a SR-04 (auditoría del repositorio, infraestructura, dependencias y prueba de webcam). La prueba básica de OBS está confirmada, pero quedan el respaldo MP4 y la comprobación de orientación y recorte del conductor. La falta de un modelo recuperable en AWS llevó a priorizar un entrenamiento reproducible. La [ruta crítica](https://trello.com/c/pImPdnIk) conserva los hitos originales y establece objetivos de tiempo, no entregas consumadas.

## 2. Ejecución del proyecto

### 2.1. Obtención de datos
Se seleccionó [State Farm Distracted Driver Detection](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data), dataset de imágenes etiquetadas. El plan indica aproximadamente 22.424 imágenes de entrenamiento originales. El inventario de AWS encontró 22.423 archivos JPG en data/, 566 MiB aproximados según du -sh y tres CSV de particiones (train, val, test). Aún no se confirma que todos los archivos correspondan a filas válidas. Se comprobará la diferencia respecto del total original mediante la auditoría.

| Clase | Comportamiento |
|---|---|
| c0 | Conducción normal |
| c1 | Escribir mensajes con mano derecha |
| c2 | Hablar por teléfono con mano derecha |
| c3 | Escribir mensajes con mano izquierda |
| c4 | Hablar por teléfono con mano izquierda |
| c5 | Manipular la radio |
| c6 | Beber |
| c7 | Alcanzar objetos detrás |
| c8 | Arreglarse el pelo o maquillarse |
| c9 | Hablar con un acompañante |

La clase es la variable objetivo. No se mezclan las etiquetas con diagnósticos de somnolencia o dirección exacta de la mirada. Se revisarán condiciones de licencia y autorización de uso antes de distribuir imágenes.

### 2.2. Metodología de entrenamiento
Seguimos CRISP-DM y Design Thinking, como propone el plan de acción y la guía SIC. Proponemos iniciar con MobileNetV2 preentrenada en ImageNet, congelar su extractor convolucional y entrenar una cabeza de clasificación de diez clases con las imágenes de entrenamiento. La extracción de características una sola vez reduce el costo de repetir convoluciones durante cada época. Los parámetros, tamaños de muestra, semilla, tiempo y resultados efectivos se registrarán tras ejecutar el entrenamiento. Validación sirve para seleccionar configuraciones; prueba se reserva para evaluar el modelo seleccionado. Se considerará una línea base adicional y fine-tuning solo si el tiempo y los resultados de validación lo permiten.

La primera versión se diseñará para 224 × 224 píxeles RGB y preprocesamiento compatible con MobileNetV2. Se evitará el espejo horizontal indiscriminado porque cambia las etiquetas laterales. El aumento de datos no crea perspectivas frontales reales a partir de imágenes laterales.

### 2.3. Flujo de trabajo
1. Comprensión del problema y alcance preventivo.
2. Inventario, análisis exploratorio y validación de rutas, clases, conductores y duplicados.
3. Preparación de imágenes y particiones disjuntas por sujeto.
4. Entrenamiento de un modelo mínimo reproducible.
5. Evaluación sobre prueba independiente, con métricas por clase y matriz de confusión.
6. Integración del modelo guardado y pruebas con entradas nuevas en Gradio.

### 2.4. Diseño del sistema
```mermaid
flowchart TD
 A[Webcam física u OBS Virtual Camera] --> B[Entrada Gradio]
 B --> C[Preprocesamiento RGB]
 C --> D[MobileNetV2 + clasificador entrenado]
 B --> E[MediaPipe: análisis facial complementario]
 D --> F[Motor de decisiones e incertidumbre]
 E --> F
 F --> G[Estado y alertas visuales]
```
Este diagrama representa la arquitectura objetivo; solo la ruta de captura, transporte y respuesta básica en AWS ha sido verificada hasta ahora. MediaPipe es complementario, no sustituye el modelo que entrenamos. La ejecución se prepara en Ubuntu 24.04.5, EC2 t3.large de AWS Academy, Python en .venv, TensorFlow/Keras, OpenCV y Gradio. No se logró la conexión SSH directa desde Windows; se empleó EC2 Instance Connect y un enlace HTTPS temporal con autenticación. No registrar enlaces de sesión o contraseñas en el informe.

## 3. Resultados

### 3.1. Preprocesamiento de datos
Se creó `src/validate_dataset.py`, que coteja los tres CSV con los archivos JPG, decodifica las imágenes, registra clases, duplicados y cruces de sujetos y hashes exactos. Genera `reports/dataset_audit.json`. La primera ejecución en AWS reveló duplicación de filas en cada CSV. No hubo rutas inexistentes, imágenes ilegibles ni solapamientos de sujetos, rutas o hashes exactos entre particiones. El resultado global fue VALIDATION FAILED por duplicados de ruta. Se implementó `src/prepare_splits.py` para deduplicar filas idénticas, rechazar conflictos de sujeto/partición y revalidar las copias en `reports/clean_splits/` sin modificar las originales. La corrección se ejecutó en AWS con CLEAN VALIDATION PASSED. Se eliminaron 17.462 filas idénticas (12.418 train, 2.621 val, 2.423 test). Las copias depuradas conservan las 17.462 imágenes legibles, 20 conductores disjuntos, diez clases por partición y cero duplicados, faltantes o cruces exactos. El directorio etiquetado train tiene 17.462 imágenes, todas incluidas en las particiones. No detecta todas las formas de duplicación aproximada.

### 3.2. Análisis exploratorio de datos (EDA)
| Indicador | Estado al redactar |
|---|---|
| JPG encontrados | 22.423 |
| Tamaño de data/ | 566M (du -sh) |
| CSV de particiones | 3 |
| Imágenes únicas legibles (train / val / test) | 12.418 / 2.621 / 2.423 |
| Conductores (train / val / test) | 14 / 3 / 3 |
| Solapamiento de sujetos, rutas y hashes entre particiones | 0 en los tres pares |
| Rutas inexistentes o imágenes ilegibles | 0 |
| Filas duplicadas de ruta (train / val / test) | 12.418 / 2.621 / 2.423 |
| Clases representadas por partición | 10 / 10 / 10 |
| Inventario del directorio etiquetado train | 17.462; cobertura 100%, cero imágenes sin listar |
| Diferencia respecto del inventario general de JPG | 4.961; no se confirma que tengan etiquetas de conductor |
| Validación tras depuración | CLEAN VALIDATION PASSED |

El ángulo de cámara, iluminación, cabina y diversidad de conductores pueden afectar la generalización. El dataset no representa automáticamente todas las condiciones reales de conducción. La evaluación con webcam y video de otra perspectiva será una comprobación complementaria, no sustituto del test independiente.

### 3.3. Modelado
No se encontraron archivos .keras ni .h5 al buscar en ~/SafeRoute excluyendo .venv. Se mantiene separado cualquier resultado histórico del repositorio: no demuestra el rendimiento de un modelo nuevo ni la disponibilidad de sus pesos. Se entrenará un modelo propio y se guardará junto con su mapa de clases. Se implementaron dataset.py, model.py, train.py y evaluate.py. Configuración inicial: 400 imágenes por clase (4.000), validación completa de 2.621 imágenes, MobileNetV2 ImageNet congelada con pooling promedio, normalización integrada [-1,1], cabeza Dense de 128 y softmax de 10 clases, Adam 0.001, hasta 30 épocas, early stopping sobre val_loss y semilla 42. Se extraerán características una vez por imagen. El modelo completo .keras y su metadato incluyen hash y configuración; se comprobará recarga. Test de 2.423 imágenes reservado para el modelo seleccionado. El entrenamiento base se ejecutó correctamente en AWS (TensorFlow 2.22.0, commit 85cbdd73160e56b9712cd73efbdad753fe09e864). Duró 380,52 s; early stopping finalizó tras 7 épocas y restauró la época 2 (val_loss 1,33198, val_accuracy 52,88%). La última época alcanzó 96,07% de accuracy de entrenamiento frente a 45,06% de validación, lo que evidencia sobreajuste. Se guardó y recargó el modelo completo con salida válida de diez clases, SHA256 fb4072f445b85d19b9d75a0c361c7b01285560dca9dd7d84b812e7e1fa1264b5. Test aún no evaluado. Se implementó improve_model.py para conservar la línea base y comparar una variante con 12.418 imágenes originales de train, una vista aumentada por imagen (sin espejo), pooling espacial 2×2, regularización L2 y dropout. La selección se hará por F1 macro de validación, con accuracy como desempate; la ejecución de la mejora está pendiente. No se garantiza superar la meta del 85%. No se presentan cifras de desempeño hasta completar la evaluación.

| Métrica del nuevo modelo | Resultado |
|---|---|
| Accuracy | Pendiente |
| Precision macro | Pendiente |
| Recall macro | Pendiente |
| F1 macro | Pendiente |
| Matriz de confusión y métricas por clase | Pendiente |
| Tiempo de entrenamiento e inferencia | Línea base: entrenamiento total 380,52 s; inferencia final pendiente |
| Identificador del artefacto evaluado | Línea base guardada y recargada; test pendiente |

### 3.4. Interfaz de usuario
Se verificó la captura continua de una webcam física y, posteriormente, OBS Virtual Camera. Tras registrar los componentes de la cámara virtual y reiniciar Windows, Chrome reconoció OBS. Gradio mostró el video y AWS respondió con un valor temporal actualizado; el usuario confirmó que Stop detuvo el envío. Esto demuestra conectividad y transporte de fotogramas, no clasificación de distracciones. La interfaz final deberá mostrar la predicción, su confianza, incertidumbre y alertas, sin inventar mediciones.

### 3.5. Pruebas y mejoras
| Prueba | Resultado comprobado |
|---|---|
| Importación de bibliotecas principales | Confirmada en AWS |
| Webcam y parada | Confirmadas |
| OBS y respuesta continua AWS | Confirmadas |
| Inferencia del clasificador propio | Recarga y predicción de una imagen de validación verificadas; streaming pendiente |
| Detección facial, orientación y ojos | Pendiente |
| Orientación real de fotogramas y región del conductor | Pendiente |
| Evaluación de perspectivas frontal/lateral | Pendiente |
| Alertas persistentes, respaldo MP4, estabilidad | Pendiente |

La presentación se hará en un entorno controlado, sin utilizar el prototipo para tomar decisiones reales de conducción. Se evitará guardar imágenes faciales por defecto, se solicitará consentimiento y se empleará contenido audiovisual autorizado. Los umbrales serán experimentales. El estado indeterminado no garantiza detectar todas las entradas fuera de distribución.

## 4. Impacto proyectado

### 4.1. Logros y beneficios
El proyecto busca demostrar la viabilidad técnica de una herramienta de asistencia no punitiva para el transporte profesional. Los logros comprobados actualmente son la preparación del entorno, el inventario de datos y la comunicación de fuentes de video con el servidor. La eventual reducción de accidentes o falsas alarmas es un beneficio esperado, no medido en este proyecto.

### 4.2. Mejoras futuras
Ampliar el dataset con perspectivas y condiciones de iluminación representativas, evaluar en conductores y vehículos diferentes, ajustar los modelos según validación, calibrar alertas y estudiar privacidad y seguridad. Cualquier uso automotriz real requeriría validación de campo y requisitos de seguridad adicionales. Posponer funciones secundarias de flotas y paneles avanzados hasta completar el núcleo.

## 5. Revisión y comentarios del equipo
Pendiente de aportes individuales y foto del equipo con autorización. No se inventan opiniones.

## 6. Revisión y comentarios del instructor
Reservado para el instructor. Idea __/10; Aplicación __/30; Resultado __/30; Gestión del proyecto __/10; Presentación e informe __/20; Total __/100.

## Fuentes y evidencias de trabajo
- SIC 2026 IA, Guía del proyecto capstone, pp. 1–3 y 6.
- SIC, Capítulo 5: Machine Learning 1 - Supervised Learning, secciones 1.3 y 1.5.
- SIC, Capítulo 11: Starting an AI Project.
- SIC, Capítulo 12: AI Capstone Project Tutorial, láminas 4–9 y caso PJ1.
- Plan de Acción SafeRoute y plantilla oficial de informe final, documentos del curso.
- [Dataset State Farm](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data).
- [PR borrador #1](https://github.com/Nicricht/SafeRoute/pull/1).
- [Tablero Trello](https://trello.com/b/YIgCoG9o/saferoute-capstone-sic-2026).

**Próxima actualización:** incorporar la validación de las particiones depuradas, configuración del entrenamiento, métricas, capturas autorizadas y pruebas. No incluir la contraseña de Gradio, credenciales AWS ni imágenes privadas.

### Registro de EDA: conteo por clase tras limpieza

| Clase | Train | Val | Test |
|---|---:|---:|---:|
| c0 | 1394 | 313 | 246 |
| c1 | 1273 | 238 | 243 |
| c2 | 1290 | 240 | 253 |
| c3 | 1271 | 288 | 250 |
| c4 | 1302 | 272 | 243 |
| c5 | 1273 | 283 | 248 |
| c6 | 1287 | 272 | 252 |
| c7 | 1049 | 243 | 240 |
| c8 | 1086 | 223 | 209 |
| c9 | 1193 | 249 | 239 |
| Total | 12418 | 2621 | 2423 |

Distribución moderadamente equilibrada; 14/3/3 conductores. La cobertura de perspectivas y la generalización externa siguen sin verificar.

### Experimento 1: línea base (validación, no test)

| Época | Accuracy train | Accuracy val | Loss val |
|---:|---:|---:|---:|
| 1 | 44.33% | 45.1% | 1.5773 |
| 2 | 80.7% | 52.88% | 1.332 |
| 3 | 89.17% | 49.98% | 1.4348 |
| 4 | 92.12% | 49.6% | 1.4646 |
| 5 | 94.63% | 43.72% | 1.7312 |
| 6 | 95.6% | 46.24% | 1.6762 |
| 7 | 96.07% | 45.06% | 1.7301 |

La época 2 fue restaurada según val_loss. La variante espacial se evaluará solamente con validación antes de elegir el modelo definitivo.
