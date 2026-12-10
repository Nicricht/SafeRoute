# SafeRoute | Informe final del proyecto Capstone

**Samsung Innovation Campus 2026 — Curso de Inteligencia Artificial**  
**Título:** Sistema inteligente de detección temprana de distracciones  
**Equipo:** SafeRoute  
**Integrantes:** Eduardo Vega, Nicolás Vega y Juan Velásquez  
**Fecha:** 03/12/2026  
**Estado:** borrador de trabajo; actualizar tras cada ejecución verificada. No constituye el informe final aprobado.

## 1. Introducción

### 1.1. Antecedentes
Elegimos trabajar con la distracción al volante porque es un problema que puede afectar tanto a quienes conducen vehículos particulares como a los conductores de transporte de carga y pasajeros. Por ejemplo, cuando una persona utiliza su teléfono mientras conduce, parte de su atención deja de estar en el camino.

A partir de este problema nos preguntamos si podríamos utilizar una cámara y un modelo de inteligencia artificial para reconocer algunas de estas conductas. Para hacerlo usamos visión por computadora, que consiste en procesar imágenes mediante un programa para obtener información sobre lo que aparece en ellas. En nuestro caso, nos interesa reconocer el comportamiento del conductor.

### 1.2. Motivación y objetivo
Nuestro objetivo es desarrollar un prototipo que pueda clasificar diez comportamientos del conductor y que sirva como base para generar alertas preventivas. Este problema corresponde al caso PJ1, conductor distraído, de Samsung Innovation Campus.

En el plan de acción nos propusimos superar el 85 % de accuracy y F1 en datos que el modelo no haya visto. Accuracy es la proporción de predicciones correctas y F1 combina dos medidas, precision y recall, que explicamos en la sección de modelado. Esta cifra es una meta que todavía no hemos alcanzado ni comprobado en el conjunto de prueba.

No buscamos afirmar que una persona conduce de manera segura solo porque el modelo reconoce una postura normal. Tampoco podemos diagnosticar somnolencia con las etiquetas que tenemos. Nuestro alcance es una prueba de concepto académica.

### 1.3. Integrantes y asignación de roles
| Integrante | Rol y aporte verificable |
|---|---|
| Eduardo Vega | Pendiente de confirmación del equipo |
| Nicolás Vega | Pendiente de confirmación del equipo |
| Juan Velásquez | Pendiente de confirmación del equipo |

El plan de acción identifica a los tres integrantes, pero no detalla sus responsabilidades individuales. No se asignan aportes sin confirmación.

### 1.4. Cronograma e hitos
Para organizar el trabajo utilizamos [Trello](https://trello.com/b/YIgCoG9o/saferoute-capstone-sic-2026). Dividimos el proyecto en 30 hitos principales y tareas más pequeñas, para identificar qué debemos hacer primero y qué depende de otras tareas. Por ejemplo, necesitamos comprobar que el dataset está correcto antes de entrenar.

Completamos la revisión del repositorio, la preparación de AWS, la instalación de las bibliotecas y la prueba de la webcam (SR-01 a SR-04). También comprobamos el funcionamiento básico de OBS, aunque todavía falta probar el respaldo MP4 y revisar la orientación y el recorte de la imagen.

Al buscar el modelo anterior en AWS no encontramos sus archivos. Por eso decidimos entrenar una nueva versión. Ya completamos la validación del dataset y obtuvimos un primer modelo guardado y recargado correctamente. Completamos tres experimentos y seleccionamos el modelo con fine-tuning parcial usando los resultados de validación.

Como la presentación es el 3 de diciembre a las 18:00, organizamos una [ruta crítica](https://trello.com/c/pImPdnIk) con las tareas indispensables y sus horarios objetivo. Esto nos permite adaptar la planificación sin dar por terminadas tareas que aún no tienen evidencia.

## 2. Ejecución del proyecto

### 2.1. Obtención de datos
Utilizamos el dataset [State Farm Distracted Driver Detection](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data), disponible en Kaggle. Un dataset es un conjunto de datos organizado para trabajar con un problema. En este caso tenemos fotografías de conductores y etiquetas que indican el comportamiento que aparece en cada imagen.

El problema corresponde al aprendizaje supervisado porque disponemos de las respuestas correctas (las etiquetas) para que el modelo aprenda a clasificar. Nuestra variable objetivo es la clase de comportamiento, no un número continuo. Por eso hablamos de clasificación multiclase y no de regresión.

El plan de acción indicaba aproximadamente 22.424 imágenes originales etiquetadas. Al revisar nuestro servidor encontramos 22.423 JPG en la carpeta general data/ (566M según el comando du -sh). Después de validar las rutas y limpiar los CSV, confirmamos que contamos con 17.462 imágenes etiquetadas únicas repartidas entre entrenamiento, validación y prueba. Las otras 4.961 del inventario general no se incorporaron automáticamente, porque no comprobamos que tuvieran etiquetas de conductor.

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

Las etiquetas permiten reconocer estas actividades, pero no indican con precisión hacia dónde mira el conductor ni si está experimentando fatiga. Antes de distribuir imágenes debemos comprobar sus condiciones de licencia y autorización.

### 2.2. Metodología de entrenamiento
Para desarrollar el proyecto seguimos CRISP-DM y Design Thinking, dos enfoques que estudiamos en Samsung Innovation Campus y que nos ayudan a organizar el problema antes de elegir una tecnología.

**Design Thinking:** es una metodología que pone las necesidades de las personas en el centro de la solución. En nuestro proyecto nos ayuda a pensar en el conductor como usuario, no solamente en el modelo de inteligencia artificial. Por ejemplo, una alerta que suena constantemente podría distraer todavía más. Por eso planteamos avisos preventivos y un prototipo que podamos probar y mejorar. No hemos realizado todavía entrevistas ni pruebas de campo con transportistas, así que no afirmamos haber validado todas las necesidades del usuario.

**CRISP-DM (Cross-Industry Standard Process for Data Mining):** es una metodología que divide un proyecto de datos en seis etapas. Nos permite regresar a una etapa anterior cuando encontramos un problema. Por ejemplo, antes de entrenar detectamos que los CSV tenían filas duplicadas y volvimos a preparar los datos.

| Etapa | ¿Qué significa? | ¿Cómo la aplicamos? |
|---|---|---|
| Comprensión del negocio | Identificar el problema y el objetivo. | Definimos la clasificación de distracciones como problema central. |
| Comprensión de los datos | Conocer el contenido y la calidad del dataset. | Contamos imágenes, conductores, clases y revisamos sus archivos. |
| Preparación de los datos | Corregir problemas y transformar datos para el modelo. | Eliminamos filas repetidas, comprobamos las particiones y preparamos las imágenes. |
| Modelado | Elegir y entrenar un modelo. | Entrenamos nuestra primera versión con MobileNetV2 y transfer learning. |
| Evaluación | Medir el desempeño con datos independientes. | Usamos validación para comparar configuraciones; completamos la prueba independiente y registramos sus limitaciones. |
| Despliegue | Hacer que el modelo pueda utilizarse. | Probamos la captura de video con Gradio en AWS; falta integrar el clasificador en directo. |

**CNN y Transfer Learning.** Elegimos una red neuronal convolucional (CNN) porque permite extraer patrones visuales de una imagen, como bordes, formas y partes de objetos, mediante filtros que se aplican sobre ella. En lugar de entrenar toda la red desde cero, utilizamos MobileNetV2 con pesos preentrenados en ImageNet. Esto se conoce como aprendizaje por transferencia: aprovechamos características visuales aprendidas anteriormente y entrenamos un nuevo clasificador para nuestras diez clases.

Congelamos el extractor de características, lo que significa que sus pesos no se modifican durante nuestro primer entrenamiento. Así podemos calcular las características de cada imagen una sola vez y reutilizarlas durante las épocas de entrenamiento. Una época es un recorrido completo por las muestras utilizadas para entrenar el clasificador. Esta decisión nos permite trabajar con la CPU de AWS sin depender de una tarjeta gráfica.

**Preprocesamiento.** Todas las imágenes deben tener un formato compatible con el modelo. Las convertimos a RGB (tres canales de color), las redimensionamos a 224 × 224 píxeles y normalizamos sus valores desde el intervalo de 0 a 255 al intervalo de -1 a 1 dentro del modelo. De esta forma mantenemos el mismo tratamiento durante el entrenamiento y la predicción.

Para mejorar el modelo realizamos un experimento con Data Augmentation, que consiste en generar variaciones de las imágenes de entrenamiento. No utilizamos el espejo horizontal indiscriminadamente, porque cambiaría el significado de las clases derecha e izquierda. Una rotación pequeña tampoco puede transformar una fotografía lateral en una fotografía frontal real.

**Separación de datos.** Utilizamos entrenamiento para ajustar los parámetros, validación para comparar modelos y prueba para evaluar el modelo seleccionado. Los conductores no se repiten entre esos grupos. Esto ayuda a evitar la fuga de datos (Data Leakage), que puede ocurrir cuando la información que debería quedar reservada para evaluar influye en el entrenamiento. La separación por persona reduce ese riesgo, aunque no garantiza por sí sola que el modelo funcione con cualquier cámara.

### 2.3. Flujo de trabajo
Nuestro trabajo parte desde los datos y termina en una aplicación que permite utilizar el modelo. Creamos scripts separados en Python para no depender de comandos largos que tendríamos que escribir nuevamente en cada sesión:

1. Revisamos los datos con validate_dataset.py.
2. Limpiamos y comprobamos las particiones con prepare_splits.py.
3. Organizamos la carga y el preprocesamiento en dataset.py.
4. Definimos la arquitectura en model.py y entrenamos con train.py.
5. Ejecutamos improve_model.py para comparar una versión candidata usando validación.
6. Dejamos evaluate.py listo para medir el modelo seleccionado sobre la partición de prueba.
7. Integraremos el modelo con la cámara y probaremos el comportamiento del prototipo.

Guardamos el código en GitHub, donde podemos consultar los cambios de cada versión. AWS nos permite ejecutar los procesos en un servidor remoto. Después de cada ejecución revisamos la salida y actualizamos las evidencias y la planificación.

### 2.4. Diseño del sistema
La arquitectura que proponemos recibe imágenes desde una cámara física o desde OBS Virtual Camera. OBS nos permite utilizar un video autorizado como entrada de cámara sin tener que construir una segunda aplicación.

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

Gradio es la biblioteca con la que construimos la interfaz de Python. Recibe los fotogramas de la cámara y los envía al servidor. MobileNetV2 será el encargado de clasificar los comportamientos. También queremos utilizar MediaPipe, una herramienta que puede localizar puntos de referencia del rostro. Esos puntos podrían ayudarnos a estimar la orientación de la cabeza y la apertura de los ojos, pero no reemplazan las diez clases ni permiten diagnosticar fatiga.

Para ejecutar el sistema usamos una instancia EC2 t3.large de AWS Academy con Ubuntu 24.04.5. Instalamos TensorFlow y Keras para trabajar con la red neuronal, OpenCV para el procesamiento de imágenes y Gradio para la interfaz. Usamos un entorno virtual de Python (.venv), que nos permite mantener las bibliotecas del proyecto separadas de las del sistema operativo.

La conexión directa por SSH desde Windows no funcionó, así que utilizamos EC2 Instance Connect. Para la prueba de la cámara empleamos un enlace HTTPS temporal protegido con autenticación. Hasta ahora comprobamos el transporte de fotogramas y la respuesta de AWS, además de entrenar y recargar el modelo por separado. La integración completa que muestra el diagrama sigue pendiente.

## 3. Resultados

### 3.1. Preprocesamiento de datos
Antes de entrenar ejecutamos validate_dataset.py para verificar que las imágenes existieran, se pudieran abrir y correspondieran a las etiquetas de los CSV. Un CSV es un archivo que organiza datos en filas y columnas. Nuestros archivos contienen el conductor (subject), la clase (classname) y el nombre de la imagen (img).

En la primera revisión encontramos 34.924 filas, aunque solamente correspondían a 17.462 imágenes diferentes. Cada partición tenía exactamente el doble de filas que de rutas únicas. Esto provocó el resultado VALIDATION FAILED. No encontramos imágenes ilegibles ni rutas inexistentes.

Para solucionar el problema creamos prepare_splits.py. El programa elimina las filas idénticas sin borrar las imágenes ni modificar los CSV originales. También comprueba que una misma imagen no tenga asignaciones contradictorias de conductor o partición. Las copias limpias quedan guardadas en reports/clean_splits/.

| Partición | Filas originales | Filas eliminadas | Imágenes únicas |
|---|---:|---:|---:|
| Entrenamiento | 24.836 | 12.418 | 12.418 |
| Validación | 5.242 | 2.621 | 2.621 |
| Prueba | 4.846 | 2.423 | 2.423 |
| Total | 34.924 | 17.462 | 17.462 |

Después de ejecutar la corrección obtuvimos CLEAN VALIDATION PASSED. El archivo reports/clean_splits/dataset_audit.json contiene la evidencia. Comprobamos que las 17.462 imágenes del directorio etiquetado estaban incluidas, que las diez clases aparecían en cada partición y que no había imágenes dañadas, duplicados exactos o conductores repetidos entre grupos.

También comparamos los hashes SHA-256 de las imágenes. Un hash funciona como una huella digital del contenido de un archivo y permite detectar copias idénticas aunque tengan nombres distintos. No encontramos cruces exactos entre particiones. Esta comprobación no garantiza detectar imágenes casi idénticas si fueron modificadas.

### 3.2. Análisis exploratorio de datos (EDA)
EDA significa Exploratory Data Analysis, o análisis exploratorio de datos. Lo realizamos para entender qué información tenemos antes de elegir o ajustar el modelo. Por ejemplo, si una clase tuviera muchas más imágenes que las otras, el clasificador podría aprender a favorecerla. Revisamos la cantidad de muestras, la distribución por clase y la separación de conductores.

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

Observamos que las diez clases están razonablemente equilibradas. Aun así, solo contamos con 20 conductores en nuestro conjunto etiquetado, distribuidos en 14, 3 y 3. Por eso nos interesa la generalización, es decir, que el modelo pueda reconocer una conducta cuando aparece una persona que no vio durante el entrenamiento. También debemos considerar el cambio de dominio (Domain Shift): si el modelo aprende con cámaras laterales y luego recibe una imagen frontal, la distribución de sus entradas cambia. Las pruebas con webcam y video nos ayudarán a estudiar este problema, pero no reemplazarán el conjunto de prueba independiente.

### 3.3. Modelado
Al buscar los archivos .keras y .h5 en AWS no encontramos el modelo anterior. Por eso entrenamos una nueva línea base, que es una primera versión funcional que utilizamos como referencia para comparar mejoras. No usamos el reporte histórico del repositorio como si correspondiera al modelo nuevo.

Para empezar elegimos 400 imágenes por clase, un total de 4.000, y mantuvimos todas las 2.621 imágenes de validación. La arquitectura utiliza MobileNetV2 congelada, Global Average Pooling (promedia los mapas de características), una capa Dense de 128 neuronas y una salida Softmax de diez clases. Dense es una capa en que las neuronas reciben las características de la capa anterior. Softmax transforma las salidas en valores que suman uno y nos permite ordenar las clases según la puntuación del modelo; eso no garantiza que esas puntuaciones estén bien calibradas.

| Parámetro | Primera versión |
|---|---|
| Imágenes train / val | 4.000 / 2.621 |
| Conductores train / val | 14 / 3 |
| Tamaño de entrada | 224 × 224 RGB |
| Optimizador | Adam |
| Learning rate | 0,001 |
| Dropout | 0,2 |
| Regularización L2 | 0,0001 |
| Épocas máximas | 30 |
| Early Stopping | Paciencia 5 sobre val_loss |
| Semilla | 42 |
| TensorFlow | 2.22.0 |

Adam es el algoritmo que ajusta los pesos del clasificador para reducir el error. El learning rate controla el tamaño de los ajustes. Dropout desactiva aleatoriamente parte de las activaciones durante el entrenamiento y L2 penaliza los pesos demasiado grandes. Ambas técnicas buscan reducir el sobreajuste. La semilla permite repetir la selección de imágenes y controlar parte de la aleatoriedad.

El primer entrenamiento terminó correctamente en 380,52 segundos (6 minutos y 21 segundos). Aunque configuramos un máximo de 30 épocas, Early Stopping detuvo el proceso después de siete y recuperó los pesos de la época 2, porque allí se obtuvo el menor val_loss (1,33198).

En la última época alcanzamos 96,07 % de accuracy en entrenamiento, pero solamente 45,06 % en validación. La versión recuperada de la época 2 obtuvo 52,88 % de accuracy en validación. Esto nos permitió reconocer un problema de sobreajuste (Overfitting): el modelo aprende a resolver muy bien las muestras conocidas, pero no consigue el mismo rendimiento con datos nuevos. La tabla de épocas al final del informe muestra este comportamiento. No corresponde afirmar que nuestro modelo tenga un 96 % de rendimiento en conductores desconocidos.

Guardamos el modelo completo como saferoute_mvp.keras y comprobamos que se podía volver a cargar y obtener diez valores de salida para una imagen de validación. Guardar el modelo completo permite reutilizar la arquitectura y sus pesos sin entrenar nuevamente cada vez que iniciamos la aplicación.

- Commit del entrenamiento: 85cbdd73160e56b9712cd73efbdad753fe09e864.
- SHA-256 del primer modelo: fb4072f445b85d19b9d75a0c361c7b01285560dca9dd7d84b812e7e1fa1264b5.

**Segundo experimento.** Para intentar reducir el sobreajuste ejecutamos improve_model.py. Conservamos el primer modelo y utilizamos las 12.418 imágenes originales de entrenamiento más una versión aumentada por cada imagen. Así trabajamos con 24.836 ejemplos, aunque las imágenes aumentadas no representan conductores nuevos. Aplicamos rotaciones, desplazamientos y cambios de contraste moderados sin invertir las clases derecha e izquierda.

También modificamos el pooling. En vez de promediar todo el mapa de características, conservamos cuatro regiones mediante pooling espacial de 2 × 2. Esto permite mantener parte de la ubicación de las manos y otros objetos en la imagen. Aumentamos el dropout a 0,5 y 0,35, usamos regularización L2 de 0,001 y redujimos el learning rate a 0,0003.

| Indicador de validación | Línea base | Modelo espacial |
|---|---:|---:|
| Accuracy | 52,88 % | 61,85 % |
| F1 macro | 51,97 % | 60,47 % |
| Pérdida (loss) | 1,33198 | 1,28741 |

El segundo experimento duró 1.917,31 segundos (31 minutos y 57 segundos). Early Stopping recuperó la primera época, que obtuvo la menor pérdida de validación. Aunque la segunda época tuvo una exactitud del 62,61 %, no fue la versión conservada.

Mejoramos la exactitud en aproximadamente 8,97 puntos porcentuales y F1 macro en 8,50 puntos porcentuales. Todavía observamos sobreajuste: en la última época, la exactitud de entrenamiento alcanzó el 96,86 % y la de validación fue 60,24 %. Tampoco alcanzamos la meta del 85 %. Como cambiamos varios parámetros a la vez, no podemos asegurar cuál de ellos causó la mejora por separado.

Seleccionamos el modelo espacial porque obtuvo el mayor F1 macro sobre los mismos datos de validación. El programa guardó y verificó el modelo completo y lo dejó como saferoute_mvp.keras para la evaluación. Conservamos la línea base. No utilizamos test para elegir la versión. El SHA-256 del modelo seleccionado es cf8101936d31f39490076b5e72c189317c5b8aad46b26462e9948cc56cdec309. Los resultados agregados están en [experimento_02.json](evidencias/experimento_02.json).

Para terminar el prototipo académico conservamos esta versión como respaldo y decidimos realizar un último experimento acotado antes de evaluar el modelo seleccionado. Dejamos para mejoras futuras la comparación adicional con regresión logística, sin afirmar que el modelo actual esté listo para seguridad vial real.

**Tercer experimento: Fine-tuning parcial.** Hasta el segundo experimento mantuvimos congelada MobileNetV2, es decir, utilizamos los pesos aprendidos en ImageNet sin modificarlos. Fine-tuning consiste en permitir que una parte de esos pesos se ajuste a nuestro problema. Para hacerlo dejamos entrenables las últimas 20 capas elegibles de MobileNetV2, excepto BatchNormalization. Esta capa normaliza activaciones y utiliza estadísticas que preferimos mantener fijas para evitar cambios bruscos. Usamos Adam con una tasa de aprendizaje de 0,00001, una muestra equilibrada de 4.000 imágenes de entrenamiento con transformaciones moderadas y las 2.621 imágenes de validación.

Como teníamos un plazo de presentación, fijamos un presupuesto interno de 36 minutos y un máximo de tres épocas, con una protección externa de 39 minutos. Conservamos el modelo espacial para poder regresar a él si la nueva versión no mejoraba.

| Época | Accuracy de validación | F1 macro de validación |
|---|---:|---:|
| 1 | 65,28 % | 63,65 % |
| 2 | 58,57 % | 57,64 % |

El proceso terminó en 678,95 segundos (11 minutos y 19 segundos). En la segunda época bajaron ambas métricas de validación, por lo que conservamos la primera, que superó al modelo espacial. El archivo de respaldo quedó intacto. El programa guardó y recargó el nuevo candidato y lo seleccionó como modelo activo. No utilizamos las imágenes de prueba para esta decisión.

| Experimento | Accuracy de validación | F1 macro de validación |
|---|---:|---:|
| Línea base | 52,88 % | 51,97 % |
| Modelo espacial | 61,85 % | 60,47 % |
| Fine-tuning parcial | 65,28 % | 63,65 % |

Desde nuestra primera versión mejoramos aproximadamente 12,40 puntos porcentuales en accuracy y 11,68 puntos en F1 macro. Sin embargo, no alcanzamos la meta del 85 % en validación y la caída en la segunda época confirma que seguir entrenando no garantiza una mejora. Decidimos cerrar los experimentos para concentrarnos en evaluar el modelo independiente e integrarlo con la cámara. No sabemos todavía cómo se comportará con una perspectiva frontal. La evaluación de prueba se presenta a continuación.

- Modelo seleccionado: saferoute_finetuned_mvp.keras, copiado a saferoute_mvp.keras.
- SHA-256: 5ac3fd36d055e31621dbdc251bbca584b7612f968e447c7fee1af9c1572bf837.
- Código: [fine_tuning.py](../src/fine_tuning.py).
- Evidencia agregada: [experimento_03.json](evidencias/experimento_03.json).

La hora límite para nuevas funcionalidades sigue siendo 15:45 del 3 de diciembre; después priorizaremos pruebas, documentación y ensayo.

**¿Cómo evaluaremos el modelo definitivo?** Accuracy indica la proporción total de predicciones correctas. Precision indica cuántas de las predicciones de una clase son realmente de esa clase. Recall indica cuántos ejemplos reales de una clase logramos identificar. F1 combina precision y recall mediante su media armónica. El promedio macro da el mismo peso a las diez clases. Además utilizaremos una matriz de confusión, que permite observar qué clases se confunden entre sí, con filas de etiquetas reales y columnas de predicciones.

Durante la primera ejecución de evaluate.py el servidor AWS anunció su apagado a las 16:16:20 UTC (13:16:20 en Chile) del 03/12/2026. La última línea de avance visible fue 480/2.423 imágenes. Reiniciamos la instancia y comprobamos que los cuatro archivos .keras seguían almacenados. Pudimos repetir la evaluación desde el inicio sin entrenar de nuevo. No conocemos todavía la causa del apagado.

**Resultados de la evaluación independiente.** Utilizamos las 2.423 imágenes reservadas de tres conductores que no aparecieron en entrenamiento ni validación. El programa verificó el hash del archivo seleccionado, las particiones y las etiquetas. Terminó con EVALUATION PASSED en 157,71 segundos. Los resultados son:

| Métrica (test independiente) | Resultado |
|---|---:|
| Accuracy | 65,17 % |
| Precision macro | 68,07 % |
| Recall macro | 64,79 % |
| F1 macro | 62,58 % |
| F1 ponderado | 63,03 % |
| Imágenes / conductores | 2.423 / 3 |
| Tiempo de evaluación | 157,71 s |
| SHA-256 | 5ac3fd36d055e31621dbdc251bbca584b7612f968e447c7fee1af9c1572bf837 |

| Clase | Precision | Recall | F1 | Cantidad |
|---|---:|---:|---:|---:|
| c0 | 77,14 % | 10,98 % | 19,22 % | 246 |
| c1 | 83,23 % | 53,09 % | 64,82 % | 243 |
| c2 | 91,67 % | 65,22 % | 76,21 % | 253 |
| c3 | 79,66 % | 92,40 % | 85,56 % | 250 |
| c4 | 85,71 % | 98,77 % | 91,78 % | 243 |
| c5 | 83,52 % | 89,92 % | 86,60 % | 248 |
| c6 | 46,34 % | 45,24 % | 45,78 % | 252 |
| c7 | 58,00 % | 96,67 % | 72,50 % | 240 |
| c8 | 35,96 % | 34,93 % | 35,44 % | 209 |
| c9 | 39,51 % | 60,67 % | 47,85 % | 239 |

La exactitud del test (65,17 %) es cercana a la de validación (65,28 %), pero no llegamos a la meta del 85 %. El desempeño tampoco es uniforme: por ejemplo, reconocimos correctamente 240 de las 243 imágenes de llamadas con mano izquierda, pero solo 27 de las 246 imágenes de conducción normal. Esto último es especialmente importante para SafeRoute, porque el modelo podría confundir una postura normal con una distracción y producir falsas alarmas. No podemos afirmar que reconoce de forma fiable la conducción normal ni que reduce accidentes. Las métricas de prueba solo representan estas imágenes y tres personas, no todas las condiciones de conducción.

Los datos por clase se transcribieron de la salida de terminal, redondeados a cuatro decimales. Guardamos las métricas agregadas en [evaluacion_test.json](evidencias/evaluacion_test.json). El script también generó reports/mvp_test_metrics.json, con la matriz de confusión y la evaluación binaria, y reports/mvp_confusion_matrix.png. Falta recuperar esos valores completos para incorporarlos al repositorio. No modificaremos los pesos ni seleccionaremos parámetros de entrenamiento usando el conjunto de prueba.

### 3.4. Interfaz de usuario
Para el prototipo elegimos Gradio porque permite crear una interfaz web directamente con Python. Primero hicimos una prueba sin el modelo de clasificación para comprobar que los fotogramas llegaban correctamente al servidor. La respuesta de AWS mostraba un valor de tiempo que cambiaba cuando recibía una nueva imagen. Así pudimos verificar que la cámara transmitía de manera continua y que el botón Stop detenía el envío.

Después instalamos OBS Studio y probamos su cámara virtual con un video de YouTube. Al principio Chrome solo mostraba la cámara física. Registramos los componentes de la cámara virtual y reiniciamos Windows; después el navegador reconoció OBS y pudimos comprobar el envío continuo de imágenes.

Esta prueba demuestra que podemos recibir video desde ambas fuentes, pero todavía no demuestra que el modelo clasifique las distracciones en directo. Implementamos una nueva versión de app/app.py que carga el modelo completo, verifica su SHA-256 contra la evaluación y utiliza el mismo preprocesamiento de entrenamiento. Mostrará las tres clases con mayor puntuación, el tiempo de procesamiento y una predicción tentativa. No convertimos las puntuaciones en alertas confirmadas ni en una afirmación de conducción segura. La primera ejecución en directo fue comprobada mediante una captura compartida por el usuario: la webcam mostró un rostro en primer plano y el modelo devolvió c7 (alcanzar detrás) con una puntuación aproximada del 99 %. No podemos comprobar la conducta real a partir de un único fotograma, pero el encuadre no representa la perspectiva de cabina del dataset. Esto ilustra que una puntuación alta no demuestra una predicción correcta cuando cambia el contexto. Conservamos la evidencia como descripción, sin publicar la fotografía facial en GitHub. Después queremos estudiar señales complementarias y persistencia temporal, sin presentar estas técnicas como mejoras demostradas del modelo. También necesitamos comprobar si la imagen invertida es solamente una vista previa o si afecta los datos enviados al modelo.

**Complemento facial.** A partir de esta prueba preparamos [hybrid_demo.py](../app/hybrid_demo.py), una aplicación separada para conservar el prototipo CNN que ya funcionó. Utilizamos MediaPipe Face Landmarker, que identifica puntos del rostro y entrega coeficientes de expresión y matrices de transformación. Estos valores permiten estudiar cambios visibles en el rostro sin reconocer la identidad de la persona. La referencia de orientación se obtiene al calibrar una postura neutral de forma explícita. Comparamos la orientación actual con esa referencia y estimamos si aparece cierre ocular bilateral o un cambio angular. No interpretamos estas señales como una medida directa de atención, mirada o fatiga.

Para evitar avisos por una sola imagen, preparamos una regla temporal: una señal debe mantenerse en al menos tres muestras durante 1,5 segundos observados, sin grandes interrupciones. Si falta un rostro, aparecen varios o no se ha calibrado la referencia, mostramos un estado indeterminado. Los umbrales (0,75 en ambos coeficientes de cierre ocular y 25 grados de cambio angular) son criterios experimentales de demostración, no valores clínicos ni resultados de un entrenamiento adicional. La CNN continúa mostrando sus diez puntuaciones por separado y no activa avisos de seguridad. No hemos validado todavía MediaPipe ni la regla temporal con una cámara real.

Usamos el modelo Face Landmarker de Google en su versión float16/1, descargado desde su distribución oficial y comprobado mediante SHA-256, sin incorporar pesos externos al repositorio. Referencia: [documentación de Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker). El nuevo código incluye una autoprueba de ejecución y reglas temporales con datos sintéticos. Al ejecutarla por primera vez en AWS, el archivo Face Landmarker se descargó y superó la comprobación de hash, pero MediaPipe no pudo cargar su biblioteca nativa porque faltaba libEGL.so.1 en Ubuntu. EGL es una biblioteca gráfica que puede ser requerida incluso en servidores sin pantalla. Propusimos instalar libegl1 con `sudo apt install -y libegl1` y repetir la autoprueba. La instalación de libegl1 terminó correctamente y eliminó el primer error. Al repetir la prueba apareció una segunda dependencia faltante, libGLESv2.so.2. Para evitar instalar bibliotecas relacionadas una por una, propusimos `sudo apt install -y libgles2 libgl1 libegl1 libglx0 libopengl0`. El modelo CNN conservó su hash correcto. Instalamos libgles2 y libopengl0; las demás bibliotecas indicadas ya estaban disponibles o se instalaron previamente. Repetimos la autoprueba y obtuvimos MODEL VERIFIED, FACE LANDMARKER LOADED y HYBRID SELF-TEST PASSED. TensorFlow Lite utilizó XNNPACK para ejecutar el detector en CPU. Las advertencias del gestor de feedback no impidieron la ejecución. La CNN clasificó la imagen de validación como c0, pero MediaPipe encontró cero rostros en esa misma imagen. Esto significa que comprobamos la carga del detector y las reglas temporales con datos sintéticos, no la detección facial positiva en condiciones reales. Debemos probar con una webcam, calibrar la postura neutral y comprobar cambios de orientación, cierre ocular y pérdida de rostro. No consideramos todavía validado el sistema híbrido como detector de distracciones. Si no funciona, conservamos app/app.py como respaldo.

**Primera ejecución híbrida con cámara.** La salida compartida por el usuario mostró un rostro detectado, coeficientes de cierre ocular izquierdo 0,41 y derecho 0,36, procesamiento total de 319 ms en una muestra y estado indeterminado porque no existía referencia neutral. La CNN mostró c5 (manipular radio) con puntuación redondeada al 100 %. No contamos con una etiqueta real de la conducta ni una secuencia temporal completa para verificar esa clasificación. Esta ejecución confirma detección facial positiva y procesamiento híbrido en directo, pero no confirma calibración, orientación relativa, avisos persistentes, rendimiento sostenido ni mejora de exactitud. El siguiente paso es comprobar la calibración y las señales faciales en una demostración controlada, manteniendo separadas las predicciones CNN y evitando afirmar seguridad real.

**Incidencia de calibración.** Durante la prueba de cámara, la solicitud de calibración quedó en cola durante al menos 37,8 segundos. Identificamos que los controles compartían el grupo de concurrencia con la transmisión continua de Gradio. Modificamos la aplicación para ejecutar calibración y reinicio fuera de la cola, mediante estado numérico aislado por sesión y un bloqueo breve para las actualizaciones. Las predicciones CNN se trasladaron a un panel técnico plegable. La corrección está versionada, pero falta comprobar su ejecución en AWS. No guardamos imágenes personales en el estado de sesión ni en el repositorio.

**Pruebas con la cámara híbrida corregida.** Comprobamos que el botón de calibración registró la referencia y que la estimación angular respondía al movimiento del rostro. En cuatro capturas observamos:

| Situación | Ángulo relativo | Procesamiento servidor | Resultado |
|---|---:|---:|---|
| Frontal | 8,5° | 376 ms | Sin señal persistente |
| Giro inicial | 28,1° | 319 ms | Observando señal, una muestra |
| Giro persistente | 36,4° | 400 ms | Aviso tras 2,5 s y seis muestras |
| Ojos cerrados | 7,9° | 359 ms | Sin aviso; coeficientes 0,64 / 0,42 |

El promedio de estas cuatro mediciones fue 363,5 ms de procesamiento del servidor; no representa una medición de la latencia completa ni del rendimiento sostenido. Confirmamos el funcionamiento de la calibración y un ejemplo de aviso por giro. En la captura de ojos cerrados, los coeficientes no alcanzaron el umbral bilateral anterior de 0,75; desconocemos la duración del cierre. Guardamos los valores en [pruebas_camara_hibrida.json](evidencias/pruebas_camara_hibrida.json), sin almacenar las fotografías en el repositorio.

Para estudiar la apertura de ojos sin depender solo de los coeficientes de expresión, implementamos una variante geométrica del Eye Aspect Ratio (EAR), descrito por Soukupová y Čech (2016), [Real-Time Eye Blink Detection using Facial Landmarks](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-CVWW-2016.pdf). La razón compara distancias verticales entre párpados con la distancia horizontal del ojo, usando coordenadas en píxeles. Calibramos una referencia por ojo en una postura frontal con los ojos abiertos. La nueva regla experimental observa una apertura igual o inferior al 60 % de esa referencia en ambos ojos, con cambio angular inferior a 20°, y mantiene el requisito temporal de 1,5 segundos y tres muestras. Los umbrales son hipótesis de demostración, no resultados validados ni diagnóstico clínico; no se ajustó la CNN ni se reutilizó test para entrenar. El cambio está implementado, pendiente de autoprueba y nueva prueba real en AWS. Conservamos en Git el commit 76bd1063 de la versión anterior que produjo las capturas.

**Acceso a la demostración.** Para reducir las interrupciones entre actualizaciones, implementamos un módulo de autenticación compartido entre las dos aplicaciones. El usuario `demo` conserva una contraseña aleatoria generada en el primer inicio y almacenada fuera del repositorio, en `~/.config/saferoute/demo_password`, con permisos de archivo 0600 y directorio 0700. No incluimos credenciales en GitHub ni desactivamos la autenticación del túnel. El enlace público de Gradio puede cambiar y el navegador puede requerir iniciar sesión de nuevo, pero la contraseña se reutiliza mientras se conserve el archivo. Falta verificar dos reinicios consecutivos en AWS.

**Segunda prueba ocular (14:03–14:04 Chile).** Las tres capturas mostraron resultados inconsistentes: apertura relativa 23 %/19 %, ángulo 6,1°, 274 ms y una muestra de cierre bilateral; apertura 174 %/154 %, ángulo 8,2°, 313 ms sin señal persistente; y apertura 163 %/140 %, ángulo 9,1°, 343 ms sin señal persistente. Las vistas previas muestran ojos cerrados, pero no verificamos sincronía entre vista previa y fotograma procesado. No se confirmó aviso ocular persistente. Implementamos una referencia ocular mediante mediana de al menos cuatro muestras recientes con 1,5 s de separación temporal total y variación acotada; añadimos número de muestra y EAR absoluto. No cambiamos los umbrales de detección ni el modelo CNN. Commit 5d248f7; pendiente ejecución en AWS.

**Plan de mejora basado en SIC.** El capítulo 5, unidades 1.1, 1.3 y 1.5, presenta el ciclo de recopilación, preprocesamiento, entrenamiento, selección mediante validación y evaluación independiente. El capítulo 11, unidad 2.1, presenta idea, prototipo y prueba en Design Thinking. Aplicamos estos principios al problema observado: verificar que el fotograma procesado corresponda a la imagen evaluada; definir escenarios observables; comprobar primero la cámara de cabina con contenido autorizado y una sola persona; medir falsos avisos, omisiones, cobertura y latencia. La mejora del clasificador para cámaras frontales exige nuevos datos representativos, etiquetas y particiones independientes por conductor/sesión. No reutilizaremos el test original para ajustar pesos. No prometemos eliminar errores ni interpretamos señales faciales como diagnóstico de fatiga. Para la presentación conservamos el modelo evaluado y limitamos las afirmaciones a funcionalidades verificadas.

**Ampliación de datos propuesta.** Comprobamos el acceso oficial de Drive&Act (solo investigación; descargas directas en https://www.driveandact.com/), DMD (revisión 2026: solo RGB de vehículo real y sujetos 1, 5, 6, 7, 9, 10, 13, 14, 23, 28, 29, 33, 36, 37; CC BY-NC-ND 4.0, https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset), AUC (acuerdo de licencia, https://heshameraqi.github.io/distraction_detection) y NTHU (solicitud académica). Preparamos `src/download_external.py` para intentar descargar archivos oficiales de Drive&Act, verificar ZIP y registrar SHA-256, con límites de tamaño/tiempo y reserva de 8 GiB de disco. Los archivos se conservan separados del conjunto original y excluidos de Git. El servidor AWS ejecutó la descarga y confirmó los tres archivos ZIP. Todavía no entrenamos ni evaluamos con ellos. DMD requiere obtener los archivos desde el portal oficial conforme a sus condiciones; no redistribuiremos material restringido. La ampliación no invalida ni sustituye la evaluación anterior.

**Descarga de Drive&Act confirmada.** Recibimos la salida de AWS que confirma los archivos de anotaciones (8.814.535 bytes, 249 entradas), pose 3D (448.854.762 bytes, 45 entradas) y video RGB (5.256.569.061 bytes, 75 entradas). En total descargamos 5.714.238.358 bytes (5,71 GB decimales). Los SHA-256 y tamaños se registraron en [driveandact_descarga.json](evidencias/driveandact_descarga.json). El programa comprobó el formato ZIP, sin verificar aún el contenido completo o la calidad de las etiquetas. Creamos src/inspect_external.py para inventariar las extensiones, rutas y ejemplos de las tablas sin extraer los archivos ni modificar las particiones de State Farm. Falta ejecutar ese inventario, comprobar la correspondencia entre videos, sujetos y etiquetas y determinar qué actividades pueden homologarse. No hemos reentrenado con estos datos.

**Inventario externo comprobado.** La inspección de los ZIP confirmó 240 CSV de anotaciones, 29 CSV de postura 3D, 30 archivos MP4 y 29 archivos de timestamps. Quedaron 14.372.737.024 bytes libres. Las tablas de actividades incluyen identificador de participante, archivo, actividad, intervalo de fotogramas y, en nivel de objeto, objeto y ubicación. Las muestras visibles pertenecen a kinect_depth, por lo que no las asignamos directamente a los videos RGB. Preparamos src/audit_external_rgb.py para revisar específicamente kinect_color, split_0, niveles task/mid/object, correspondencia de archivos, etiquetas, intervalos y separación de participantes. Todavía no verificamos alineación temporal efectiva, integridad de video ni equivalencia semántica con State Farm. No se extrajeron ni entrenaron imágenes adicionales.

**Auditoría RGB de Drive&Act confirmada.** En la partición oficial split_0 comprobamos 8.479 filas de nivel tarea, 10.294 de nivel intermedio y 9.969 de nivel objeto. En nivel intermedio hay 6.642 segmentos de entrenamiento (10 participantes), 1.430 de validación (2) y 2.222 de prueba (3). No hubo participantes compartidos entre particiones ni intervalos numéricos inválidos ni anotaciones sin video correspondiente en los tres niveles. Detectamos un video del participante 9 sin archivo de timestamps; queda excluido de la prueba piloto. Las etiquetas de nivel intermedio incluyen 471 segmentos de interacción con teléfono, 359 de llamadas, 159 de beber, 474 de pantalla multimedia, 756 de alcanzar objetos y 2.797 de permanecer sentado. Estas cantidades no son imágenes independientes ni garantizan equivalencia con las clases de State Farm. Permanecer sentado no implica atención vial; alcanzar un objeto no especifica asiento trasero; usar una pantalla no equivale necesariamente a operar una radio. Registramos [la evidencia agregada](evidencias/driveandact_auditoria_rgb.json). Preparamos src/probe_external_rgb.py para comprobar la decodificación de hasta tres videos de distintos participantes de entrenamiento y un fotograma de muestra por actividad disponible; usa archivos temporales y conserva una reserva de disco de 8 GiB. Falta ejecutar la prueba y verificar visualmente la correspondencia temporal y semántica. No usamos validación ni prueba para elegir los fotogramas piloto y no entrenamos ni modificamos los modelos anteriores.

**Prueba piloto RGB completada.** El usuario confirmó 24 de 24 fotogramas decodificados en 8,15 segundos, sin videos omitidos. En los ejemplos visibles, los videos tienen 960 × 540 píxeles y 15 FPS. El programa no exportó imágenes y no modificó el modelo. Registramos la evidencia en [driveandact_piloto.json](evidencias/driveandact_piloto.json). El éxito de lectura no verifica la convención temporal ni que cada imagen corresponda visualmente a la anotación. Preparamos app/compare_external_pilot.py para realizar inferencias con los mismos fotogramas de entrenamiento y el modelo de SHA-256 ya evaluado. Solo llamadas y bebida tienen una correspondencia aproximada suficientemente específica para contar coincidencias provisionales; las demás etiquetas se comparan descriptivamente. El resultado no se considerará una estimación de accuracy externa. La revisión visual opcional se limita a localhost, sin publicar imágenes mediante un túnel. Falta ejecutar el comparador y revisar las imágenes. No iniciamos otro entrenamiento.

**Comparación exploratoria externa completada.** Ejecutamos el clasificador congelado en 24 fotogramas de tres participantes de la partición de entrenamiento de Drive&Act (vp3, vp1 y vp7). De los seis fotogramas con etiquetas aproximadamente comparables (tres llamadas y tres bebidas), coincidieron dos: una llamada (vp1) y una bebida (vp7). No interpretamos 2/6 como accuracy externa ni las otras 18 imágenes como aciertos o errores, porque sus etiquetas no son equivalentes. El modelo predijo c8 siete veces, c6 seis veces y c9 cuatro veces. Por ejemplo, un fotograma de vp7 anotado como sitting_still recibió c6 con 92,2 % de puntuación. Observamos concentración de predicciones según participante; la dependencia del contexto es una hipótesis que requiere revisión visual, no una conclusión causal. Las 24 predicciones, con puntuaciones redondeadas tal como aparecen en la terminal, se conservan en [driveandact_comparacion.json](evidencias/driveandact_comparacion.json). No se exportaron imágenes ni modificó el modelo. Sigue pendiente validar visualmente la alineación semántica y temporal, preparar nuevas clases compatibles y desarrollar una segunda versión con evaluación independiente. Priorizamos cerrar el prototipo verificable y los entregables de presentación antes de reentrenar, según el cierre técnico acordado.

**Inicio de SafeRoute V2.** El usuario autorizó iniciar V2. Se creó una rama experimental separada de la V1, sin alterar los modelos anteriores ni main. En esta etapa implementamos un experimento auxiliar de cuatro grupos: interacción con teléfono, llamada, bebida y otras actividades observadas (no significa conducción segura). Comparamos regresión logística sobre características congeladas de MobileNetV2 preentrenada, con State Farm solo frente a State Farm + Drive&Act; mismo protocolo de validación por participante, preprocesamiento y configuración. Usamos hasta 100 ejemplos por grupo/dominio de entrenamiento y 40 de validación, seleccionados por participante con semilla 42; en Drive&Act se limita a un fotograma candidato por anotación y se excluye el video sin timestamps. Los índices y la equivalencia semántica siguen siendo provisionales. La etapa no reemplaza las diez clases C0–C9 requeridas por QA-04, no modifica V1, no usa test ni publica fotogramas, y no se despliega. El programa src/v2_pilot.py tiene presupuesto interno de 360 s, conserva 8 GiB libres y genera métricas de validación separadas por dominio. Ejecutamos el piloto en AWS y registramos los resultados a continuación. Para elegir una segunda versión definitiva necesitamos validar visualmente etiquetas y alineación, conservar cobertura de las diez clases, evaluar independientemente y cumplir criterios RF/RNF de Trello, incluyendo 5 FPS, p95 500 ms y meta de accuracy 85 %. La presentación mantiene prioridad y V1 sigue siendo respaldo.

**Resultados del primer piloto V2.** Comparamos regresión logística sobre características congeladas de MobileNetV2. En A usamos 400 muestras State Farm de entrenamiento (100 por grupo); en B añadimos 222 muestras Drive&Act (56 interacción teléfono, 25 llamada, 41 bebida, 100 otras actividades). Validamos ambos con 160 muestras State Farm y 69 Drive&Act (15, 4, 10 y 40 respectivamente), de participantes separados.

| Validación | A accuracy / F1 macro | B accuracy / F1 macro |
|---|---|---|
| State Farm | 63,12 % / 63,56 % | 66,25 % / 65,57 % |
| Drive&Act | 56,52 % / 22,26 % | 65,22 % / 42,54 % |

El piloto terminó en 166,78 s. En Drive&Act mejoramos 8,70 puntos de accuracy y 20,28 de F1 macro, según las cifras redondeadas de la terminal. La comparación es exploratoria y usa cuatro grupos auxiliares, no las diez clases del modelo V1. No podemos concluir que se alcanzó una exactitud de 85 %, ni comparar directamente estos resultados de validación con el test de V1. Solo hay cuatro muestras de llamadas en la validación externa y falta verificar la alineación semántica y temporal. No utilizamos test ni cambiamos los pesos de V1. Evidencia: [v2_piloto_validacion.json](evidencias/v2_piloto_validacion.json).

**Aprendizaje por conjuntos (Ensemble Learning).** En el capítulo 5, unidad 8, Samsung presenta votación, bagging/Random Forest y boosting. Preparamos src/v2_ensemble.py para aplicar estos métodos sobre las mismas características visuales: regresión logística, Random Forest, SVM, KNN, árbol de decisión, Naive Bayes y Gradient Boosting, además de VotingClassifier de voto duro con tres miembros fijados de antemano (logística, Random Forest y SVM). Random Forest agrega árboles entrenados con muestras bootstrap; Gradient Boosting añade árboles secuencialmente para reducir el error de la función de pérdida. En voto duro, cada modelo emite una clase y se selecciona la mayoría; los empates de tres clases se contabilizan, porque scikit-learn desempata por índice de clase y no por evidencia adicional. Los clasificadores comparten características de una misma CNN y pueden equivocarse de manera correlacionada. La caché local de características no contiene imágenes y permanece fuera de Git; se comprueba su procedencia y hash antes de reutilizarla. Compararemos accuracy, F1 macro, reporte por grupo, matriz y tiempo de clasificación por muestra en ambos dominios. El tiempo de clasificación excluye extracción CNN, red y cámara, por lo que no demuestra el RNF de latencia. El experimento se ejecutó en AWS; resultados a continuación. No seleccionaremos con test ni desplegaremos un ganador sin validación independiente y cobertura de requisitos C0–C9.

**Resultados de Ensemble Learning.** El experimento concluyó en 186,55 segundos con 622 muestras de entrenamiento y dos validaciones (160 State Farm y 69 Drive&Act). La extracción de características quedó en caché privada. No usamos test ni cambiamos V1.

| Método | Accuracy SF | F1 macro SF | Accuracy DA | F1 macro DA |
|---|---:|---:|---:|---:|
| logistic | 66,25 % | 65,57 % | 65,22 % | 42,54 % |
| random_forest | 51,25 % | 49,67 % | 65,22 % | 36,53 % |
| svm | 59,38 % | 58,30 % | 65,22 % | 37,15 % |
| voting | 60,00 % | 58,75 % | 69,57 % | 43,37 % |
| knn | 40,00 % | 40,32 % | 60,87 % | 36,24 % |
| decision_tree | 30,00 % | 27,26 % | 37,68 % | 31,45 % |
| naive_bayes | 56,25 % | 54,81 % | 57,97 % | 18,69 % |
| boosting | 41,25 % | 40,28 % | 65,22 % | 45,80 % |

Voting obtiene la mayor exactitud en Drive&Act (69,57 %), pero pierde 6,25 puntos de exactitud en State Farm frente a logística. Gradient Boosting tiene el mayor F1 macro externo (45,80 %). Logística tiene el mayor promedio simple de F1 macro entre ambos dominios (54,055 %, sobre valores redondeados). No elegimos un ganador de producción: las validaciones se reutilizan para desarrollo, solo hay cuatro ejemplos de llamada en la validación externa y no tenemos equivalencia completa con C0–C9. Voting registró dos empates triples en State Farm y ninguno en Drive&Act. Los tiempos de entrenamiento y resultados están en [v2_ensemble_validacion.json](evidencias/v2_ensemble_validacion.json); el reporte por clase y tiempos de inferencia detallados permanecen en AWS.

**Siguiente prueba de integración de modelos.** Implementamos src/v2_fusion.py para comprobar si la regresión logística auxiliar, entrenada sobre características de ambos datasets, ayuda a la CNN original de diez clases. Evaluaremos exactamente las mismas 800 imágenes de validación State Farm (80 por clase, semilla fija, dentro de la partición separada por conductor) antes y después de aplicar una multiplicación de puntuaciones por la raíz cuadrada de la puntuación auxiliar del grupo compatible. El peso 0,5 se fija antes de ejecutar; no es calibración ni garantía de seguridad. Se conserva el mapeo C0–C9 y la lateralidad depende de la CNN. Mediremos accuracy, F1 macro, recall C0 y cantidad de ejemplos C0 predichos como otra clase. No significa que esas predicciones generen una alarma real. La evaluación sigue siendo de desarrollo, sin test y sin desplegar la fusión. Esta prueba queda pendiente en AWS; V1 permanece intacta. Mantendremos el cierre técnico acordado y la prioridad de los documentos oficiales.

**Error detectado en la primera ejecución de fusión.** Al revisar la salida de AWS observamos que el programa procesó 320 imágenes, no las 800 previstas. La causa fue reutilizar balanced() de v2_pilot.py: su bucle recorre únicamente cuatro grupos auxiliares, por lo que omitió las clases C4–C9. En esa muestra incompleta, la CNN obtuvo accuracy 80,00 %, F1 macro 33,71 % y recall C0 73,75 % (21 errores C0 de 80); con fusión fueron 78,13 %, 33,28 % y 70,00 % (24 errores C0 de 80). Cambiaron 18 predicciones; duración 46,35 s. Estos resultados se invalidan como comparación de diez clases y no se interpretan como mejora ni estimación de desempeño del sistema completo. Conservamos [la evidencia del error](evidencias/v2_fusion_prueba_invalida.json). Corregimos la selección mediante sample_train() de dataset.py, que muestrea las diez clases con semilla fija dentro de la partición de validación separada por conductor. Añadimos dos controles de cobertura: antes de inferir y antes de generar métricas deben existir exactamente 80 imágenes por cada clase. Conservamos los archivos locales del ensayo inválido y no cambiamos el peso de fusión de 0,5. La nueva ejecución corrigió la cobertura, como se explica a continuación; la CNN original y el conjunto test permanecieron intactos.

**Resultado de la fusión corregida y decisión de selección.** Comprobamos que la selección incluye exactamente 80 imágenes por cada una de las diez clases (800 en total). La ejecución tardó 98,39 s y produjo estos resultados:

| Indicador de validación | CNN original | CNN + regresión logística auxiliar |
|---|---:|---:|
| Accuracy | 64,375 % (515/800) | 62,125 % (497/800) |
| F1 macro | 62,9307 % | 60,9253 % |
| Recall C0 | 81,25 % | 78,75 % |
| C0 predichas como otra clase | 15/80 | 17/80 |

La fusión cambió 86 predicciones y redujo el total de aciertos en 18. No adoptamos esta configuración de peso 0,5 porque empeoró las tres métricas comparadas. Los resultados de cuatro grupos auxiliares de Drive&Act y los ocho algoritmos de Samsung mantienen su valor exploratorio, pero no prueban una mejora de C0–C9. El promedio de procesamiento por imagen de 114,95 ms corresponde a lotes, no a latencia de la cámara ni a percentil 95. Esta validación reutilizada no equivale al test independiente de 2.423 imágenes de V1. No ajustamos con test ni modificamos los pesos. Conservamos los experimentos positivos y negativos en [v2_fusion_validacion.json](evidencias/v2_fusion_validacion.json). La decisión es mantener V1 para la demostración, con el trabajo V2 en rama experimental, priorizar las pruebas pendientes del prototipo y consolidar los entregables oficiales. No afirmamos que V2 sea más exacta en las diez clases ni que hayamos alcanzado la meta del 85 %.

**Reorientación del prototipo al objetivo de transporte profesional.** El usuario precisó que SafeRoute debe apoyar la prevención de distracciones visuales en conductores de buses y camiones, no limitarse a clasificar acciones de manos. Mantenemos los diez comportamientos C0–C9 exigidos en Trello como módulo complementario y conservamos la CNN evaluada; la prioridad es observar apertura ocular, orientación de cabeza y desplazamiento ocular por separado, identificar persistencia y avisar cuando existe evidencia suficiente. Una mirada breve hacia un espejo puede ser necesaria para conducir; no consideramos toda desviación una distracción. La calibración debe representar la dirección frontal de la vía, no necesariamente mirar al lente. Sin contexto vial y validación no afirmamos saber dónde mira realmente una persona ni prevenir accidentes. Como referentes técnicos consultamos el protocolo de [Driver Engagement para vehículos comerciales de Euro NCAP](https://cdn.euroncap.com/commercial-vehicles/assets/euro_ncap_cv_protocol_safe_driving_driver_engagement_v10_7314f86cb9.pdf) y la [documentación de Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker). No afirmamos conformidad con ningún estándar.

Implementamos app/dms_demo.py como versión separada, preservando app/hybrid_demo.py. A partir de los puntos del iris y los extremos de cada ojo calculamos desplazamientos relativos en coordenadas locales normalizadas por ancho ocular. Calibramos mediana de varias muestras de cabeza, apertura e iris; exigimos ambos ojos visibles, coherencia bilateral y una orientación cercana a la referencia para inferir cambios oculares. Si la medición no es estimable, mostramos estado indeterminado. Umbrales experimentales: 0,14 y 0,10 anchos oculares en ejes horizontal y vertical; aviso tras 2 s de cambio de iris o cabeza y 1,5 s de cierre bilateral, con al menos tres muestras y sin interrupciones importantes. Estos números son hipótesis de prueba, no límites clínicos ni normativos. El código incluye autopruebas sintéticas de desplazamiento ocular, recuperación, desviación breve, desacuerdo entre ojos y ausencia de rostro. Aún falta ejecutar la autoprueba y comprobar los escenarios con cámara; no hay datos de exactitud de mirada ni validación en vehículos pesados. No entrenamos otra CNN ni incorporamos Pose como requisito de esta etapa. Para una versión posterior priorizaremos datos de zonas de mirada como [DMD](https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset) (licencia y subconjunto disponible por comprobar antes de uso) o [DG-Unicamp](https://pdpcosta.github.io/DG-Unicamp/dg.html), y datos consentidos de la cabina objetivo, con participantes y sesiones separados. Las pruebas serán estacionarias, incluyendo frente, espejos breves, ojos desviados sin mover cabeza, cierre sostenido, recuperación y pérdida de seguimiento. Mantener las limitaciones de uso experimental y ausencia de afirmaciones de seguridad certificada.

**Panel de demostración consolidado.** Implementamos `app/dashboard.py` (commit 06f97110) usando la CNN V1 verificada y las reglas faciales existentes, sin desplegar la fusión V2 descartada. Añadimos estados visuales, sonido opcional con prueba manual y enfriamiento de cinco segundos, contador e historial numérico de hasta 50 avisos por sesión, FPS procesados y p95 de procesamiento del servidor sobre una ventana de hasta 120 muestras, y un vigilante que pasa a indeterminado cuando no llegan fotogramas recientes. La telemetría no incluye red ni latencia extremo a extremo. El historial no es persistente ni almacena imágenes; falta comprobar temporales del framework y política de datos. Incluimos autopruebas de reglas de avisos y sonido; todavía no ejecutadas en AWS. Pendientes: verificar arranque, calibración multimuestreo, cierre ocular sostenido, sonido en navegador, pérdida de flujo, OBS/MP4, estabilidad y requisitos RF/RNF restantes. Arranque: `python app/dashboard.py --share`. Respaldo: `python app/hybrid_demo.py --share`. Mantuvimos V1 y main sin cambios.

**Entregables de presentación.** Se generaron y renderizaron dos archivos editables a partir de las plantillas originales SIC: SafeRoute_Informe_Final_SIC.docx (14 páginas, seis secciones, evaluación reservada al instructor) y SafeRoute_Presentacion_SIC.pptx (10 diapositivas con notas del expositor para siete minutos). Se entregaron como archivos en el chat; las versiones binarias no se han subido al repositorio. Falta incorporar comentarios, roles y foto reales del equipo con autorización; actualizar la prueba final del dashboard y verificar el ensayo. No se atribuyen aportes no confirmados ni se afirma cumplir requisitos pendientes.

**Pruebas DMS de cámara (15:25–15:28 Chile).** La autoprueba sintética del DMS pasó en AWS y el usuario pudo entrar a la interfaz protegida. En las capturas legibles observamos calibraciones de seis y ocho muestras. Con postura frontal, cambio angular de 7,7°, desplazamientos de iris pequeños y sin señal persistente; con giro de 33,4°, nueve muestras y 4,0 s observados, se generó aviso; con giro de 56,4° y 1,5 s, el sistema aún observaba la señal, como corresponde al umbral experimental de 2 s. En el cierre ocular frontal (6,7°), la apertura relativa fue 21 %/15 %, con cuatro muestras y 1,5 s mostrados, pero el estado seguía siendo Observando señal; no confirmamos el aviso, dado que el tiempo se redondea y no tenemos una secuencia completa. En contraluz se observó estado indeterminado (apertura 66 %/58 %). Los valores EAR mostrados con giros grandes pueden deformarse por la perspectiva y no deben interpretarse como apertura real; la regla ocular está restringida a ángulo inferior a 20°. Cinco muestras de procesamiento fueron 271, 266, 266, 324 y 362 ms (promedio 297,8 ms del servidor, no latencia extremo a extremo ni p95). Registramos [evidencia numérica](evidencias/dms_camara_1528.json) sin imágenes personales ni datos de acceso. Falta demostrar alerta de iris con cabeza fija, alerta ocular persistente, recuperación y pérdida de seguimiento, y probar cabina estacionaria con iluminación adecuada. No afirmamos haber estimado zonas de mirada reales, detectado somnolencia clínica ni evitado accidentes. La CNN sigue siendo complementaria y no genera avisos. No entrenamos otro modelo ni modificamos umbrales a partir de estas capturas.

**Pruebas adicionales DMS (15:32 Chile).** En tres capturas legibles observamos giro de 34,3° durante 1,0 s (tres muestras, 327 ms, todavía observando); perfil pronunciado con pérdida de detección facial (280 ms, estado indeterminado); y cierre ocular aparente con contraluz, 4,6° de ángulo, apertura relativa 45 %/65 % (300 ms, estado indeterminado). La regla bilateral exige que ambas aperturas sean iguales o inferiores al 60 %, por lo que esta última captura no activa la señal de cierre. La vista previa puede no estar sincronizada con la inferencia; no atribuimos causalidad únicamente a la iluminación. No ajustamos umbrales usando estas capturas. Sigue pendiente confirmar cierre ocular sostenido y desplazamiento de iris con cabeza fija, así como pruebas estacionarias de cabina. Evidencia agregada en [dms_camara_1532.json](evidencias/dms_camara_1532.json). El giro sostenido fue confirmado en pruebas anteriores, pero no implica detección validada de distracción. Priorizamos la entrega oficial y conservamos la versión funcional, sin otro entrenamiento.

**Consolidación de interfaz y entrega académica.** Creamos una variante separada `app/dms_dashboard.py` (commit 07e28688), manteniendo la aplicación DMS previa, las reglas y los pesos de la CNN sin cambios. Presenta estados visuales destacados, motivo del aviso, contador de entradas al estado de aviso por sesión y un sonido opcional con botón de prueba. El navegador puede bloquear reproducción automática; no afirmamos que el sonido ni la nueva interfaz hayan superado pruebas AWS. La clave privada persistente se reutiliza; no se guardan contraseñas ni imágenes de las pruebas en Git. Los documentos de entrega fueron preparados a partir de las plantillas SIC, conservando resultados, errores experimentales y límites. Los roles individuales, comentarios y foto del equipo siguen pendientes de aportes confirmados. La versión de demostración permanece experimental, no validada para conducción real. El cierre no implica que todos los RF/RNF estén satisfechos.

**Rediseño centrado en el usuario.** Simplificamos la pantalla de `app/dms_demo.py` con una interfaz oscura, cámara, calibración breve y un único estado visual con mensajes sencillos y colores acompañados de texto. Las mediciones y predicciones CNN quedan en Información técnica, cerrada por defecto. Agregamos una actualización visual a estado indeterminado cuando no llegan fotogramas recientes, para no mostrar un aviso antiguo como si fuera actual. No cambiamos las reglas faciales, el modelo entrenado ni sus métricas; la CNN sigue sin activar avisos. El cambio está versionado en `b3e40d7d` y contiene una autoprueba de nueve estados visuales; la ejecución en AWS y la comprobación visual con cámara siguen pendientes.

**Corrección de legibilidad tras la prueba de interfaz.** La captura confirmó que el aviso de giro se mostraba en blanco, sin explicar la señal concreta, y el panel técnico tenía poco contraste y desplazamiento horizontal. Corregimos la presentación con fondo, borde y texto propios de cada estado, iconos diferenciados y mensajes específicos para giro de cabeza, cierre bilateral y desplazamiento ocular estimado. El cambio `684c33bc` conserva las reglas y el modelo; incluye doce casos de autoprueba de presentación. Pendiente comprobar visualmente en AWS.

**Respuesta temprana de la demostración (versión experimental).** El usuario indicó que el aviso tardaba demasiado para el objetivo de asistencia en cabinas de transporte de pasajeros. En `eb9306f0` hicimos visible el aviso amarillo desde la primera señal medible, con una indicación concreta de acción. Para pruebas estacionarias redujimos el intervalo solicitado de transmisión de 0,50 a 0,25 s y los umbrales de persistencia de 1,5 a 1,0 s para cierre bilateral y de 2,0 a 1,5 s para giro de cabeza o desplazamiento ocular; se siguen exigiendo al menos tres muestras. La CNN conserva sus pesos y se pausa por defecto para priorizar el análisis facial; puede activarse desde Detalles del sistema. Añadimos medición del procesamiento facial y total del servidor y casos sintéticos de transición, recuperación y muestras insuficientes. Estos tiempos son hipótesis de prueba, no latencias medidas ni umbrales validados para conducción. Pendiente ejecutar autopruebas y comparar tiempo extremo a extremo y falsas alarmas (parpadeos y observación de espejos) en cabina estacionaria. No desplegar durante conducción real ni afirmar prevención de accidentes.

**Prueba desde celular.** El usuario informó que la cámara móvil quedaba esperando y que un video lateral no reunía muestras estables para calibrar. Identificamos una posible contención de la cola de Gradio (una transmisión simultánea); ampliamos a dos sesiones y protegimos las inferencias compartidas con un bloqueo por fotograma. La referencia sigue siendo independiente por sesión. Renombramos el botón a Configurar cámara, aclaramos que la postura de referencia corresponde a la vía frontal y mostramos el número de muestras válidas cuando faltan. No relajamos los criterios de calidad. Cambio `37c52394`, pendiente de probar en celular y AWS; no confirma que el bloqueo sea la única causa.

**Configuración guiada y compatibilidad móvil.** En `c87cfe83` incorporamos preparación automática tras consentimiento explícito, con espera de cuatro segundos y verificación de muestras estables. Solicitamos cámara frontal y resolución ideal 640×480, conservando compatibilidad con versiones de Gradio mediante inspección de parámetros. Añadimos aviso de interrupción de video y diagnóstico mediante fotografía, que no genera alertas temporales. En `c14f4d7e` incorporamos modo limitado a orientación de cabeza si después de diez segundos hay referencia angular estable pero no se obtiene referencia ocular válida; se informa explícitamente la indisponibilidad de ojos y mirada. No se afirma atención ni seguridad. Incluimos pruebas sintéticas de preparación completa, limitada y fallida; ejecución en AWS y compatibilidad móvil siguen pendientes. Se mantienen modelo, umbrales de alertas y autenticación. No se garantiza funcionamiento de cámaras laterales ni en conducción real.

**Alternativa de cámara móvil.** Tras un nuevo reporte de cámara no disponible pese a aceptar permisos, agregamos `Modo celular alternativo` en `b7c3c1ab`. Usa la API nativa del navegador getUserMedia, vista previa con playsinline y captura JPEG acotada a 640 píxeles en el lado mayor, sin utilizar el componente de transmisión webcam de Gradio. El backend comparte las reglas de detección, mantiene una referencia separada para el modo móvil y muestra errores de permisos, cámara ocupada, falta de cámara o contexto HTTPS. El envío periódico es experimental, no se almacena video de forma intencional y el modelo permanece sin cambios. Incluimos autoprueba del decodificador; falta ejecutar en AWS y comprobar en el teléfono. No se ha establecido la causa exacta del fallo original.

**Simplificación de estado visual.** Por solicitud del usuario, `fd94cc5c` reemplaza el mensaje principal «Mirada no detectable» por «Monitoreo parcial». Se conserva el estado interno indeterminado y el diagnóstico técnico, sin cambiar las señales, umbrales ni demás avisos. Verificación visual en AWS pendiente.

### 3.5. Pruebas y mejoras
| Prueba | Resultado comprobado |
|---|---|
| Importación de bibliotecas principales | Confirmada en AWS |
| Webcam y parada | Confirmadas |
| OBS y respuesta continua AWS | Confirmadas |
| Inferencia del clasificador propio | Recarga, evaluación completa en 2.423 imágenes y predicción en directo comprobadas; exactitud externa no medida |
| Detección facial, orientación y ojos | Rostro, calibración y aviso de giro comprobados; cierre ocular no confirmado, EAR pendiente de prueba |
| Orientación real de fotogramas y región del conductor | Pendiente |
| Evaluación de perspectivas frontal/lateral | Pendiente |
| Alertas persistentes, respaldo MP4, estabilidad | Pendiente |

Realizaremos las pruebas de la presentación en un entorno controlado, no durante la conducción real. Queremos que el sistema pueda indicar un resultado indeterminado cuando no tenga suficiente información, en lugar de mostrar una clase como si siempre fuera correcta. Esto no garantiza detectar todas las imágenes desconocidas. También debemos utilizar contenido autorizado, pedir consentimiento y evitar guardar imágenes faciales por defecto. Las alertas todavía tendrán umbrales experimentales.

## 4. Impacto proyectado

### 4.1. Logros y beneficios
Con este proyecto buscamos aprender a utilizar la inteligencia artificial para reconocer comportamientos que podrían afectar la atención de un conductor. Hasta ahora logramos preparar el servidor, corregir un problema real del dataset, entrenar y guardar una primera red neuronal y comprobar la captura de video.

Uno de los aprendizajes más importantes es que un modelo puede obtener resultados altos durante el entrenamiento y, aun así, equivocarse con personas nuevas. Por eso consideramos necesario medir el desempeño antes de confiar en sus predicciones.

Si el sistema llega a funcionar adecuadamente, podría servir como apoyo preventivo y no punitivo para el transporte profesional. No hemos medido una reducción de accidentes ni demostrado que las alertas eviten riesgos reales, por lo que estos beneficios son esperados.

### 4.2. Mejoras futuras
Nos gustaría ampliar el dataset con imágenes de diferentes cámaras, vehículos, conductores y condiciones de iluminación. También queremos mejorar el modelo mediante pruebas de validación, incorporar el análisis facial y comprobar que las alertas no aparezcan por un movimiento breve o un parpadeo normal.

Antes de utilizar SafeRoute en un vehículo real tendríamos que realizar pruebas de campo, revisar la privacidad de las imágenes y validar los requisitos de seguridad correspondientes. Por ahora preferimos terminar un prototipo que podamos explicar, medir y demostrar antes de agregar funciones secundarias como gestión de flotas.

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

**Próxima actualización:** incorporar la matriz de confusión y las métricas binarias completas, además de las pruebas de integración. Mantener las evidencias libres de credenciales e imágenes privadas.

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

Podemos observar que ninguna clase domina claramente las tres particiones. La separación por conductores es de 14/3/3. Todavía falta comprobar el rendimiento con perspectivas nuevas.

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

Recuperamos la época 2 porque tenía la menor pérdida de validación. En las épocas posteriores vemos que la exactitud de entrenamiento aumenta mientras la de validación disminuye. Esta diferencia motivó nuestro segundo experimento. Comparamos la variante espacial utilizando únicamente validación antes de evaluar el modelo definitivo.

### Experimento 2: variante espacial (validación, no test)

| Época | Accuracy train | Accuracy val | Loss val |
|---:|---:|---:|---:|
| 1 | 63.61 % | 61.85 % | 1.2874 |
| 2 | 87.49 % | 62.61 % | 1.3150 |
| 3 | 92.11 % | 61.92 % | 1.3699 |
| 4 | 94.02 % | 59.75 % | 1.4887 |
| 5 | 95.22 % | 61.58 % | 1.4774 |
| 6 | 96.18 % | 61.12 % | 1.5550 |
| 7 | 96.86 % | 60.24 % | 1.6064 |

La primera época fue restaurada por su menor pérdida de validación. No evaluamos este modelo en test porque no fue el seleccionado final.
