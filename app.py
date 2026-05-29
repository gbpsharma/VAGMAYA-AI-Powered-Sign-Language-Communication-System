from flask import Flask
from flask import render_template
from flask import request
from flask import jsonify

import cv2
import numpy as np
import base64

from services.predictor import predict_frame

app=Flask(__name__)

@app.route("/")
def home():

	return render_template(
		"index.html"
	)

@app.route(
	"/predict",
	methods=["POST"]
)
def predict():

	data=request.json

	image_data=data["image"]

	image_data=image_data.split(",")[1]

	image_bytes=base64.b64decode(
		image_data
	)

	np_arr=np.frombuffer(
		image_bytes,
		np.uint8
	)

	frame=cv2.imdecode(
		np_arr,
		cv2.IMREAD_COLOR
	)

	result=predict_frame(
		frame
	)

	return jsonify(
		{
			"label":result["label"],
			"confidence":round(
				result["confidence"]*100,
				2
			),
			"bbox":result["bbox"],
			"landmarks":result["landmarks"]
		}
	)

if __name__=="__main__":

	app.run(
		debug=True
	)