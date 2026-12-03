# AGENTS.md — SafeRoute

## Responsabilidad del asistente de desarrollo
El asistente es responsable también de redactar, completar y mantener el informe del Capstone al día con el trabajo efectivo del equipo. No esperar a la última etapa para documentar. Esta instrucción fue confirmada por el usuario el 03/12/2026.

## Protocolo obligatorio por tarea
1. Desarrollar código reutilizable en archivos versionados, respetando la rama de trabajo y los cambios existentes.
2. Proporcionar comandos breves de sincronización y ejecución en AWS; el usuario ejecuta allí cuando el asistente no dispone de acceso directo.
3. Verificar las salidas reales y registrar errores, correcciones, configuración, comandos, métricas, duración y evidencia pertinente.
4. Actualizar en el mismo ciclo `docs/informe_final.md`, siguiendo las seis secciones de la plantilla oficial Samsung SIC, y el hito o tarjeta correspondiente de Trello.
5. Confirmar los cambios mediante commits en la rama de trabajo. No dejar el informe exclusivamente en el chat.
6. Cuando existan métricas nuevas, conservar los experimentos previos, distinguir train/validation/test, registrar versión y hash del modelo, método, resultados, limitaciones y decisión de selección. No evaluar test para seleccionar hiperparámetros.
7. Guardar evidencias agregadas aptas para compartir en el repo cuando proceda: tablas, métricas, gráficas, diagramas y resultados de pruebas. No publicar credenciales, enlaces autenticados temporales, imágenes personales ni datasets o pesos sin verificar sus permisos.
8. Mantener el README y la presentación coherentes con el informe. Preparar el Word oficial y el PowerPoint oficial antes de la presentación; no confundir el borrador Markdown con el Word final.
9. No inventar aportes individuales, resultados, citas, fechas ni funcionalidades. Distinguir objetivo, implementación, ejecución confirmada y pendiente. No dar por terminadas tareas sin evidencia.
10. Mantener `main` intacta sin autorización y trabajar con PR borrador.

## Prioridad inmediata
Presentación SIC 03/12/2026 a las 18:00 (Chile). Primero modelo propio funcional, evaluación independiente y prototipo; luego cierre documental y ensayo. La guía y plantilla oficiales de Samsung son la referencia académica. El informe debe explicar tanto los logros como las limitaciones, incluyendo sobreajuste, cambio de dominio y alcance no certificado.

## Fuente de seguimiento
- Informe: docs/informe_final.md
- Trello: https://trello.com/b/YIgCoG9o/saferoute-capstone-sic-2026
- Ruta crítica: https://trello.com/c/pImPdnIk
- PR: https://github.com/Nicricht/SafeRoute/pull/1

## Estilo obligatorio del informe y presentación
Redactar en español natural, con voz de estudiante en primera persona plural para el trabajo del equipo. Explicar cada concepto técnico al introducirlo: qué significa, cómo se aplicó realmente en SafeRoute y por qué se eligió; incluir ejemplos concretos del proyecto, no una sucesión de tecnicismos. Mantener el rigor y la terminología de Samsung, cifras verificadas, limitaciones y evidencias. No atribuir a una persona aportes o experiencias no confirmados. No inventar resultados. Esta pauta aplica a toda actualización futura del informe, Word y PowerPoint.

## Cierre técnico acordado
Último fine-tuning con presupuesto interno de 36 minutos y límite externo de 39 minutos. Preservar modelo espacial SHA-256 cf8101936d31f39490076b5e72c189317c5b8aad46b26462e9948cc56cdec309. Seleccionar exclusivamente mediante validación completa y verificar recarga; no repetir experimentos después del test. Congelar funcionalidades a las 15:45 del 03/12/2026 Chile. MediaPipe Face prioritario; Pose únicamente si aporta valor comprobable; detección de objetos adicional postergada. Proteger demostración y respaldo, y reservar tiempo para Word, PowerPoint y ensayo.
