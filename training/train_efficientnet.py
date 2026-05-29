import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adam
import os

dataset_path="../dataset"

img_size=224

batch_size=32

epochs=20

train_datagen=ImageDataGenerator(
	preprocessing_function=preprocess_input,
	validation_split=0.2,
	rotation_range=20,
	zoom_range=0.2,
	width_shift_range=0.2,
	height_shift_range=0.2,
	shear_range=0.15,
	brightness_range=[0.8,1.2],
	horizontal_flip=False,
	fill_mode="nearest"
)

train_generator=train_datagen.flow_from_directory(
	dataset_path,
	target_size=(img_size,img_size),
	batch_size=batch_size,
	class_mode="categorical",
	subset="training",
	shuffle=True
)

validation_generator=train_datagen.flow_from_directory(
	dataset_path,
	target_size=(img_size,img_size),
	batch_size=batch_size,
	class_mode="categorical",
	subset="validation",
	shuffle=False
)

num_classes=len(train_generator.class_indices)

print("Classes:")
print(train_generator.class_indices)

base_model=EfficientNetB0(
	weights="imagenet",
	include_top=False,
	input_shape=(224,224,3)
)

base_model.trainable=False

x=base_model.output

x=GlobalAveragePooling2D()(x)

x=BatchNormalization()(x)

x=Dropout(0.5)(x)

x=Dense(
	256,
	activation="relu"
)(x)

x=BatchNormalization()(x)

x=Dropout(0.3)(x)

output_layer=Dense(
	num_classes,
	activation="softmax"
)(x)

model=Model(
	inputs=base_model.input,
	outputs=output_layer
)

loss_function=tf.keras.losses.CategoricalCrossentropy(
	label_smoothing=0.1
)

model.compile(
	optimizer=Adam(learning_rate=0.001),
	loss=loss_function,
	metrics=["accuracy"]
)

early_stop=EarlyStopping(
	monitor="val_loss",
	patience=5,
	restore_best_weights=True
)

reduce_lr=ReduceLROnPlateau(
	monitor="val_loss",
	factor=0.2,
	patience=2,
	min_lr=0.000001
)

checkpoint=ModelCheckpoint(
	"../models/best_asl_model.keras",
	monitor="val_accuracy",
	save_best_only=True,
	mode="max"
)

history=model.fit(
	train_generator,
	validation_data=validation_generator,
	epochs=epochs,
	callbacks=[
		early_stop,
		reduce_lr,
		checkpoint
	]
)

os.makedirs("../models",exist_ok=True)

model.save("../models/final_asl_model.keras")

print("TRAINING COMPLETED")
print("BEST MODEL SAVED")