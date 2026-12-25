import cv2
import numpy as np
import mediapipe as mp

options= mp.tasks.vision.FaceLandmarkerOptions(
	base_options=mp.tasks.BaseOptions(
		model_asset_path="models/face_landmarker.task"
	),
	output_facial_transformation_matrixes=True
)

detector=mp.tasks.vision.FaceLandmarker.create_from_options(options)

def analizar(imagen):
	imagen=mp.Image(
		image_format=mp.ImageFormat.SRGB,
		data=imagen
	)
	return detector.detect(imagen)

def detectar(imagen):
	return analizar(imagen).face_landmarks

def angulos(imagen):
	resultado=analizar(imagen)
	if not resultado.facial_transformation_matrixes:
		return None
	matriz=resultado.facial_transformation_matrixes[0]
	rotacion=np.array(matriz[:3,:3], dtype=float)
	pitch,yaw,roll=cv2.RQDecomp3x3(rotacion)[0]
	return yaw, pitch, roll
