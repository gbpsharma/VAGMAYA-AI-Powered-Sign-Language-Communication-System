import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pyttsx3
import time
from collections import deque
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

engine=pyttsx3.init()
engine.setProperty('rate',150)

mp_hands=mp.solutions.hands

hands=mp_hands.Hands(
	static_image_mode=False,
	max_num_hands=1,
	min_detection_confidence=0.7,
	min_tracking_confidence=0.7
)

mp_draw=mp.solutions.drawing_utils

cap=cv2.VideoCapture(0)

prediction_buffer=deque(maxlen=15)

current_text=""

last_added_character=""
last_added_time=0

cooldown_seconds=1.5

while True:
	
	success,frame=cap.read()
	
	if not success:
		break
	
	frame=cv2.flip(frame,1)
	
	rgb_frame=cv2.cvtColor(
		frame,
		cv2.COLOR_BGR2RGB
	)
	
	results=hands.process(rgb_frame)
	
	stable_prediction=""
	confidence=0.0
	
	if results.multi_hand_landmarks:
		
		for hand_landmarks in results.multi_hand_landmarks:
			
			h,w,c=frame.shape
			
			x_list=[]
			y_list=[]
			
			for lm in hand_landmarks.landmark:
				
				x=int(lm.x*w)
				y=int(lm.y*h)
				
				x_list.append(x)
				y_list.append(y)
			
			x_min=max(min(x_list)-20,0)
			y_min=max(min(y_list)-20,0)
			x_max=min(max(x_list)+20,w)
			y_max=min(max(y_list)+20,h)
			
			hand_img=frame[
				y_min:y_max,
				x_min:x_max
			]
			
			if hand_img.size!=0:
				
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
				
				label=class_names[class_index]
				
				prediction_buffer.append(
					label
				)
				
				if len(prediction_buffer)>0:
					
					stable_prediction=max(
						set(prediction_buffer),
						key=prediction_buffer.count
					)
				
				current_time=time.time()
				
				if confidence>0.75:
					
					if stable_prediction!=last_added_character:
						
						if current_time-last_added_time>cooldown_seconds:
							
							current_text+=stable_prediction
							
							last_added_character=stable_prediction
							
							last_added_time=current_time
				
				cv2.rectangle(
					frame,
					(x_min,y_min),
					(x_max,y_max),
					(0,255,0),
					2
				)
				
				cv2.putText(
					frame,
					f"{stable_prediction} {confidence:.2f}",
					(x_min,y_min-10),
					cv2.FONT_HERSHEY_SIMPLEX,
					1,
					(0,255,0),
					2
				)
			
			mp_draw.draw_landmarks(
				frame,
				hand_landmarks,
				mp_hands.HAND_CONNECTIONS
			)
	
	cv2.rectangle(
		frame,
		(10,10),
		(1250,80),
		(0,0,0),
		-1
	)
	
	cv2.putText(
		frame,
		"TEXT: "+current_text,
		(20,55),
		cv2.FONT_HERSHEY_SIMPLEX,
		1,
		(0,255,255),
		2
	)
	
	cv2.imshow(
		"VAGMAYA - ASL Detection",
		frame
	)
	
	key=cv2.waitKey(1) & 0xFF
	
	if key==27:
		break
	
	elif key==32:
		
		current_text+=" "
		last_added_character=""
	
	elif key==13:
		
		if current_text.strip()!="":
			
			print("\nFINAL TEXT:")
			print(current_text)
			
			engine.say(current_text)
			engine.runAndWait()
	
	elif key==8:
		
		if len(current_text)>0:
			
			current_text=current_text[:-1]
		
		last_added_character=""
	
	elif key==ord('c'):
		
		current_text=""
		last_added_character=""

cap.release()
cv2.destroyAllWindows()