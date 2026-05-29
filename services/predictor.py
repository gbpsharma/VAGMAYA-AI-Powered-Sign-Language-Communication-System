import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from tensorflow.keras.applications.efficientnet import preprocess_input

model=tf.keras.models.load_model(
	"models/best_asl_model.keras",
	compile=False
)

class_names=[
	'0','1','2','3','4','5','6','7','8','9',
	'A','B','C','D','E','F','G','H','I','J',
	'K','L','M','N','O','P','Q','R','S','T',
	'U','V','W','X','Y','Z'
]

mp_hands=mp.solutions.hands

hands=mp_hands.Hands(
	static_image_mode=False,
	max_num_hands=1,
	min_detection_confidence=0.7,
	min_tracking_confidence=0.7
)

def predict_frame(frame):

	rgb=cv2.cvtColor(
		frame,
		cv2.COLOR_BGR2RGB
	)

	results=hands.process(rgb)

	if not results.multi_hand_landmarks:

		return {
			"label":"-",
			"confidence":0,
			"bbox":None,
			"landmarks":[]
		}

	h,w,c=frame.shape

	for hand_landmarks in results.multi_hand_landmarks:

		x_list=[]
		y_list=[]

		landmarks=[]

		for lm in hand_landmarks.landmark:

			x=int(lm.x*w)
			y=int(lm.y*h)

			x_list.append(x)
			y_list.append(y)

			landmarks.append(
				{
					"x":x,
					"y":y
				}
			)

		x_min=max(min(x_list)-20,0)
		y_min=max(min(y_list)-20,0)

		x_max=min(max(x_list)+20,w)
		y_max=min(max(y_list)+20,h)

		hand_img=frame[
			y_min:y_max,
			x_min:x_max
		]

		if hand_img.size==0:

			return {
				"label":"-",
				"confidence":0,
				"bbox":None,
				"landmarks":[]
			}

		hand_img=cv2.resize(
			hand_img,
			(224,224)
		)

		hand_img=np.array(
			hand_img,
			dtype=np.float32
		)

		hand_img=np.expand_dims(
			hand_img,
			axis=0
		)

		hand_img=preprocess_input(
			hand_img
		)

		predictions=model.predict(
			hand_img,
			verbose=0
		)

		class_index=np.argmax(
			predictions
		)

		confidence=float(
			np.max(predictions)
		)

		label=class_names[
			class_index
		]

		return {
			"label":label,
			"confidence":confidence,
			"bbox":
			{
				"x_min":x_min,
				"y_min":y_min,
				"x_max":x_max,
				"y_max":y_max
			},
			"landmarks":landmarks
		}

	return {
		"label":"-",
		"confidence":0,
		"bbox":None,
		"landmarks":[]
	}